// QT Clustering Benchmark - Hybrid MPI + OpenMP + CUDA Version
//
// Parallelisation strategy (unconditional: MPI, OpenMP and CUDA are always used):
//  * MPI: every round, the unclustered seed points (one candidate cluster per
//    seed) are split across ranks in interleaved order.  Each rank evaluates
//    the cardinality of its candidate clusters, then an MPI_Allgather picks the
//    global winner (largest cardinality, ties -> lowest seed index, exactly the
//    sequential rule).  The winning seed's owner rank regenerates that cluster
//    and the membership is broadcast to all ranks.
//  * CUDA: each rank owns one GPU (selected by shared-memory node rank).  A
//    block-per-seed kernel evaluates candidate clusters on the GPU: blocks
//    cooperatively initialise curMax[c] = dist(seed,c), then repeatedly pick
//    the eligible candidate minimising curMax (block reduction by
//    (value, index), thresholds strict) and relax curMax with the distance
//    row of the newly added point.  This is O(K*N) per seed instead of the
//    sequential O(K^2*N).
//  * OpenMP: (a) the exact double-precision distance matrix is built by all
//    CPU cores and uploaded to the GPU (single source of truth, so CPU and GPU
//    see bit-identical distances); (b) within every round, a fraction of each
//    rank's seeds is evaluated concurrently on the CPU cores by an OpenMP team
//    while the GPU kernel for the remaining seeds runs asynchronously on a
//    stream launched by the master thread -- CPU and GPU work overlap.
//  * The winning cluster is regenerated with the same GPU kernel (member list
//    output) so its membership is bit-consistent with the evaluation.
//
// Semantics preserved exactly: greedy addition of the point minimising the
// maximum distance to current members subject to that maximum < threshold;
// smallest candidate index wins ties; largest cardinality wins among seeds,
// smallest seed index wins ties.  Distances are IEEE doubles throughout
// (no fast-math), so results match the sequential program bit for bit.

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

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

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t _e = (expr);                                               \
        if (_e != cudaSuccess) {                                               \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                   \
                         cudaGetErrorString(_e), __FILE__, __LINE__);          \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// Synthetic data (identical generator / seed sequence as the sequential code)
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

// ---------------------------------------------------------------------------
// OpenMP: build the full exact double distance matrix once (row parallel).
// ---------------------------------------------------------------------------
void buildDistanceMatrix(const std::vector<Point>& points, std::vector<double>& D) {
    const int N = static_cast<int>(points.size());
    D.assign(static_cast<size_t>(N) * static_cast<size_t>(N), 0.0);
    const double* xs = reinterpret_cast<const double*>(points.data());
    double* __restrict__ d = D.data();
#pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        const double xi = xs[2 * static_cast<size_t>(i)];
        const double yi = xs[2 * static_cast<size_t>(i) + 1];
        double* __restrict__ row = d + static_cast<size_t>(i) * static_cast<size_t>(N);
#pragma omp simd
        for (int j = 0; j < N; ++j) {
            const double dx = xi - xs[2 * static_cast<size_t>(j)];
            const double dy = yi - xs[2 * static_cast<size_t>(j) + 1];
            row[j] = std::sqrt(dx * dx + dy * dy);
        }
    }
}

// ---------------------------------------------------------------------------
// CPU candidate evaluation (OpenMP worker).  Identical semantics to the GPU
// kernel: maintain curMax[c] = max distance from c to current members, add
// the eligible c minimising curMax (strictly < threshold, lowest index on
// ties) until none remains.
// ---------------------------------------------------------------------------
inline void evalSeedCPU(const double* __restrict__ D,
                        const unsigned char* __restrict__ clustered,
                        int seed, int N, double threshold,
                        double* __restrict__ curMax,
                        unsigned char* __restrict__ inCl,
                        int& outCard) {
    const double* srow = D + static_cast<size_t>(seed) * static_cast<size_t>(N);
    for (int c = 0; c < N; ++c) {
        curMax[c] = srow[c];
        inCl[c] = 0;
    }
    inCl[seed] = 1;
    int card = 1;
    while (card < N) {
        int best = -1;
        double bestVal = threshold;  // eligible values are strictly < threshold
        for (int c = 0; c < N; ++c) {
            if (clustered[c] || inCl[c]) continue;
            const double v = curMax[c];
            if (v < bestVal) {  // strict: keeps lowest index on ties
                bestVal = v;
                best = c;
            }
        }
        if (best < 0) break;
        inCl[best] = 1;
        ++card;
        const double* row = D + static_cast<size_t>(best) * static_cast<size_t>(N);
        for (int c = 0; c < N; ++c) {
            const double v = row[c];
            if (v > curMax[c]) curMax[c] = v;
        }
    }
    outCard = card;
}

// ---------------------------------------------------------------------------
// CUDA: one block per seed.  Block-reduction argmin by (value, index).
// outMembers != nullptr only for the single-seed regeneration launch.
// ---------------------------------------------------------------------------
__global__ void evalSeedsKernel(const double* __restrict__ D,
                                const unsigned char* __restrict__ clustered,
                                const int* __restrict__ seeds,
                                int N, double threshold,
                                double* __restrict__ curMaxAll,
                                unsigned char* __restrict__ inClAll,
                                int* __restrict__ outCard,
                                int* __restrict__ outMembers) {
    const int s = static_cast<int>(blockIdx.x);
    const int seed = seeds[s];
    const int tid = static_cast<int>(threadIdx.x);
    const int bs = static_cast<int>(blockDim.x);

    double* __restrict__ curMax = curMaxAll + static_cast<size_t>(s) * static_cast<size_t>(N);
    unsigned char* __restrict__ inCl = inClAll + static_cast<size_t>(s) * static_cast<size_t>(N);
    const double* __restrict__ srow = D + static_cast<size_t>(seed) * static_cast<size_t>(N);

    for (int c = tid; c < N; c += bs) {
        curMax[c] = srow[c];
        inCl[c] = (c == seed) ? 1 : 0;
    }
    __syncthreads();

    __shared__ double shVal[256];
    __shared__ int shIdx[256];
    __shared__ int sBest;
    __shared__ int sCard;
    if (tid == 0) {
        sCard = 1;
        if (outMembers) outMembers[0] = seed;
    }

    for (int iter = 0; iter < N - 1; ++iter) {
        double localVal = threshold;  // sentinel: only values < threshold eligible
        int localIdx = INT_MAX;
        for (int c = tid; c < N; c += bs) {
            if (clustered[c] || inCl[c]) continue;
            const double v = curMax[c];
            if (v < localVal || (v == localVal && c < localIdx)) {
                localVal = v;
                localIdx = c;
            }
        }
        shVal[tid] = localVal;
        shIdx[tid] = localIdx;
        __syncthreads();
        for (int stride = bs >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const double ov = shVal[tid + stride];
                const int oi = shIdx[tid + stride];
                if (ov < shVal[tid] || (ov == shVal[tid] && oi < shIdx[tid])) {
                    shVal[tid] = ov;
                    shIdx[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            sBest = (shIdx[0] == INT_MAX) ? -1 : shIdx[0];
            if (sBest >= 0) {
                inCl[sBest] = 1;
                ++sCard;
                if (outMembers) outMembers[sCard - 1] = sBest;
            }
        }
        __syncthreads();
        if (sBest < 0) break;
        const double* __restrict__ row =
            D + static_cast<size_t>(sBest) * static_cast<size_t>(N);
        for (int c = tid; c < N; c += bs) {
            const double v = row[c];
            if (v > curMax[c]) curMax[c] = v;
        }
        __syncthreads();
    }
    if (tid == 0) outCard[s] = sCard;
}

// ---------------------------------------------------------------------------
// Hybrid QT clustering.  Replicated state on all ranks; collectives keep the
// rounds in lock-step.  Returns the clusters (identical on every rank).
// ---------------------------------------------------------------------------
std::vector<Cluster> qtClusteringHybrid(const std::vector<Point>& points,
                                        const double threshold,
                                        int rank, int size) {
    const int N = static_cast<int>(points.size());
    const size_t NN = static_cast<size_t>(N) * static_cast<size_t>(N);

    // --- OpenMP: host distance matrix -------------------------------------
    std::vector<double> hD;
    buildDistanceMatrix(points, hD);
    // --- CUDA: device per rank (node-local rank -> distinct GPU) ----------
    MPI_Comm nodeComm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &nodeComm);
    int nodeRank = 0, devCount = 0;
    MPI_Comm_rank(nodeComm, &nodeRank);
    CUDA_CHECK(cudaGetDeviceCount(&devCount));
    const int dev = (devCount > 0) ? (nodeRank % devCount) : 0;
    CUDA_CHECK(cudaSetDevice(dev));    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // One arena allocation (256B-aligned carve-up): far less driver overhead
    // than seven separate cudaMallocs when several ranks start concurrently.
    unsigned char* dArena = nullptr;
    auto alignUp = [](size_t v) { return (v + 255) & ~static_cast<size_t>(255); };
    const size_t offD = 0;
    const size_t offClustered = offD + alignUp(NN * sizeof(double));
    const size_t offInCl = offClustered + alignUp(static_cast<size_t>(N));
    const size_t offCurMax = offInCl + alignUp(static_cast<size_t>(N) * static_cast<size_t>(N));
    const size_t offSeeds = offCurMax + alignUp(NN * sizeof(double));
    const size_t offOutCard = offSeeds + alignUp(static_cast<size_t>(N) * sizeof(int));
    const size_t offMembers = offOutCard + alignUp(static_cast<size_t>(N) * sizeof(int));
    const size_t arenaBytes = offMembers + alignUp(static_cast<size_t>(N) * sizeof(int));
    CUDA_CHECK(cudaMalloc(&dArena, arenaBytes));
    double* dD = reinterpret_cast<double*>(dArena + offD);
    unsigned char* dClustered = dArena + offClustered;
    unsigned char* dInCl = dArena + offInCl;
    double* dCurMax = reinterpret_cast<double*>(dArena + offCurMax);
    int* dSeeds = reinterpret_cast<int*>(dArena + offSeeds);
    int* dOutCard = reinterpret_cast<int*>(dArena + offOutCard);
    int* dMembers = reinterpret_cast<int*>(dArena + offMembers);
    CUDA_CHECK(cudaMemcpy(dD, hD.data(), NN * sizeof(double), cudaMemcpyHostToDevice));
    std::vector<unsigned char> clustered(static_cast<size_t>(N), 0);
    std::vector<int> unclustered(N);
    for (int i = 0; i < N; ++i) unclustered[i] = i;
    std::vector<Cluster> clusters;

    std::vector<int> localSeeds, gpuSeeds, gpuSlots, cpuSlots;
    std::vector<int> cards, gpuCards;
    std::vector<int> bestLocal(static_cast<size_t>(size) * 2);

    const int ompThreads = omp_get_max_threads();
    // Per-round OpenMP team: capped at 8 threads.  The GPU evaluates ~99% of
    // seeds (it is worth hundreds of CPU cores on this memory-bound kernel);
    // a small CPU team concurrently evaluates a ~1% slice so it never becomes
    // the straggler, and repeatedly waking a huge team every round costs more
    // than the CPU slice could ever save.  The full OpenMP team is still used
    // for the (once-only, compute-heavy) distance-matrix build above.
    const int roundThreads = std::max(1, std::min(ompThreads, 8));
    const double cpuShare = static_cast<double>(roundThreads) /
                            (static_cast<double>(roundThreads) + 1024.0);

    const int BLOCK = 256;

    while (!unclustered.empty()) {
        // --- MPI partition: interleaved seeds over ranks ------------------
        localSeeds.clear();
        for (size_t p = 0; p < unclustered.size(); ++p) {
            if (static_cast<int>(p % static_cast<size_t>(size)) == rank)
                localSeeds.push_back(unclustered[p]);
        }
        const int L = static_cast<int>(localSeeds.size());

        // --- split local seeds between GPU and OpenMP CPU team ------------
        gpuSeeds.clear();
        gpuSlots.clear();
        cpuSlots.clear();
        {
            double acc = 0.0;
            for (int i = 0; i < L; ++i) {
                acc += cpuShare;
                if (acc >= 1.0) {
                    acc -= 1.0;
                    cpuSlots.push_back(i);
                } else {
                    gpuSeeds.push_back(localSeeds[static_cast<size_t>(i)]);
                    gpuSlots.push_back(i);
                }
            }
            if (L >= 2 && gpuSeeds.empty()) {
                const int slot = cpuSlots.back();
                cpuSlots.pop_back();
                gpuSeeds.push_back(localSeeds[static_cast<size_t>(slot)]);
                gpuSlots.push_back(slot);
            }
        }
        cards.assign(static_cast<size_t>(std::max(L, 1)), 0);
        gpuCards.assign(static_cast<size_t>(std::max(static_cast<int>(gpuSeeds.size()), 1)), 0);
        const int G = static_cast<int>(gpuSeeds.size());
        const int C = static_cast<int>(cpuSlots.size());

        // --- hybrid evaluation round --------------------------------------
        // Master thread launches the GPU kernel (async); the OpenMP team
        // evaluates the CPU seeds concurrently; the master then joins.
        if (L > 0) {
#pragma omp parallel num_threads(roundThreads)
            {
                const int tn = omp_get_thread_num();
                if (tn == 0) {
                    if (G > 0) {
                        CUDA_CHECK(cudaMemcpyAsync(dClustered, clustered.data(),
                                                   static_cast<size_t>(N),
                                                   cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(dSeeds, gpuSeeds.data(),
                                                   static_cast<size_t>(G) * sizeof(int),
                                                   cudaMemcpyHostToDevice, stream));
                        evalSeedsKernel<<<static_cast<unsigned int>(G), BLOCK, 0, stream>>>(
                            dD, dClustered, dSeeds, N, threshold, dCurMax, dInCl,
                            dOutCard, nullptr);
                    }
                }
#pragma omp for schedule(static)
                for (int ci = 0; ci < C; ++ci) {
                    const int slot = cpuSlots[static_cast<size_t>(ci)];
                    thread_local std::vector<double> tlCur;
                    thread_local std::vector<unsigned char> tlIn;
                    if (static_cast<int>(tlCur.size()) != N) {
                        tlCur.assign(static_cast<size_t>(N), 0.0);
                        tlIn.assign(static_cast<size_t>(N), 0);
                    }
                    evalSeedCPU(hD.data(), clustered.data(), localSeeds[static_cast<size_t>(slot)],
                                N, threshold, tlCur.data(), tlIn.data(),
                                cards[static_cast<size_t>(slot)]);
                }
                if (tn == 0 && G > 0) {
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    CUDA_CHECK(cudaMemcpy(gpuCards.data(), dOutCard,
                                          static_cast<size_t>(G) * sizeof(int),
                                          cudaMemcpyDeviceToHost));
                }
#pragma omp barrier
            }
            for (int gi = 0; gi < G; ++gi)
                cards[static_cast<size_t>(gpuSlots[static_cast<size_t>(gi)])] =
                    gpuCards[static_cast<size_t>(gi)];
        }

        // --- local + global winner (max card, tie -> lowest seed) ---------
        int myCard = 0;
        int mySeed = INT_MAX;
        for (int i = 0; i < L; ++i) {
            const int cd = cards[static_cast<size_t>(i)];
            const int sd = localSeeds[static_cast<size_t>(i)];
            if (cd > myCard || (cd == myCard && sd < mySeed)) {
                myCard = cd;
                mySeed = sd;
            }
        }
        int myPair[2] = {myCard, mySeed};
        MPI_Allgather(myPair, 2, MPI_INT, bestLocal.data(), 2, MPI_INT, MPI_COMM_WORLD);
        int bestCard = -1;
        int bestSeed = INT_MAX;
        int ownerRank = -1;
        for (int r = 0; r < size; ++r) {
            const int cd = bestLocal[static_cast<size_t>(2 * r)];
            const int sd = bestLocal[static_cast<size_t>(2 * r + 1)];
            if (cd > bestCard || (cd == bestCard && sd < bestSeed)) {
                bestCard = cd;
                bestSeed = sd;
                ownerRank = r;
            }
        }
        if (bestSeed == INT_MAX || bestCard <= 0) break;

        // --- regenerate winning cluster on its owner's GPU, broadcast -----
        std::vector<int> members(static_cast<size_t>(bestCard), -1);
        if (rank == ownerRank) {
            int seedHost = bestSeed;
            int cardHost = 0;
            CUDA_CHECK(cudaMemcpy(dSeeds, &seedHost, sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpyAsync(dClustered, clustered.data(),
                                       static_cast<size_t>(N),
                                       cudaMemcpyHostToDevice, stream));
            evalSeedsKernel<<<1, BLOCK, 0, stream>>>(dD, dClustered, dSeeds, N, threshold,
                                                     dCurMax, dInCl, dOutCard, dMembers);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(&cardHost, dOutCard, sizeof(int), cudaMemcpyDeviceToHost));
            if (cardHost == bestCard) {
                CUDA_CHECK(cudaMemcpy(members.data(), dMembers,
                                      static_cast<size_t>(cardHost) * sizeof(int),
                                      cudaMemcpyDeviceToHost));
            }
        }
        MPI_Bcast(members.data(), bestCard, MPI_INT, ownerRank, MPI_COMM_WORLD);

        Cluster cl;
        cl.seed_point = bestSeed;
        cl.members = members;
        clusters.push_back(cl);
        for (int m : members) clustered[static_cast<size_t>(m)] = 1;
        unclustered.erase(
            std::remove_if(unclustered.begin(), unclustered.end(),
                           [&clustered](int idx) { return clustered[static_cast<size_t>(idx)]; }),
            unclustered.end());
    }

    CUDA_CHECK(cudaFree(dArena));
    CUDA_CHECK(cudaStreamDestroy(stream));
    MPI_Comm_free(&nodeComm);    return clusters;
}

// ---------------------------------------------------------------------------
// Validation (rank 0, sequential printout as in the original)
// ---------------------------------------------------------------------------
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
    for (size_t i = 0; i < membership.size(); ++i)
        if (membership[i] >= 0) clustered_count++;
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
    int provided = MPI_THREAD_FUNNELED;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    (void)provided;
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);    const bool isRoot = (rank == 0);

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
        fflush(stdout);
    }

    // Identical replicated data on every rank (rank 0 generates, broadcast).
    std::vector<Point> points(static_cast<size_t>(num_points));
    if (isRoot) generateSyntheticData(points, num_points);
    MPI_Bcast(points.data(), num_points * 2, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    auto cluster_start = std::chrono::high_resolution_clock::now();

    const std::vector<Cluster> clusters = qtClusteringHybrid(points, threshold, rank, size);
    auto cluster_end = std::chrono::high_resolution_clock::now();
    const double local_time_sec = std::chrono::duration<double>(cluster_end - cluster_start).count();
    double global_time_sec = 0.0;
    MPI_Reduce(&local_time_sec, &global_time_sec, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (isRoot) {
        auto cluster_time = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::duration<double>(global_time_sec));
        double time_sec = global_time_sec;
        if (time_sec <= 0.0) time_sec = 1e-9;
        printf("Clustering time: %ld ms\n", static_cast<long>(cluster_time.count()));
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
               total_clustered, num_points, 100.0 * total_clustered / num_points);
        printf("Average cluster size: %.2f\n", avg_cluster_size);
        printf("Maximum cluster size: %d\n", max_cluster_size);
        printf("Performance: %.1f clusters/s, %.1f points/s\n",
               clusters.size() / time_sec, num_points / time_sec);

        if (printResults) {
            std::vector<double> membershipData;
            membershipData.reserve(static_cast<size_t>(num_points));
            std::vector<int> membership(static_cast<size_t>(num_points), -1);
            for (size_t c = 0; c < clusters.size(); ++c) {
                for (size_t i = 0; i < clusters[c].members.size(); ++i) {
                    membership[clusters[c].members[i]] = static_cast<int>(c);
                }
            }
            for (int m : membership) membershipData.push_back(static_cast<double>(m));
            print_results(membershipData, "ClusterMembership");
        }
        fflush(stdout);
    }

    int exitCode = 0;
    if (validate && isRoot) {
        const bool valid = validateClusters(clusters, points, threshold);
        printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
        fflush(stdout);
        if (!valid) exitCode = 1;
    }    MPI_Finalize();    return exitCode;
}
