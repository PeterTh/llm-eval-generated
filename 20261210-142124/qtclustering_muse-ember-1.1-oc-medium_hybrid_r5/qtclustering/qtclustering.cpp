// QT Clustering Benchmark - Hybrid MPI + OpenMP + CUDA Version
//
// Parallelisation strategy (semantics-preserving):
//  * The sequential algorithm repeatedly, for every unclustered seed,
//    greedily grows a candidate cluster by adding the point minimising
//    max-distance to current members (subject to diameter < threshold),
//    then commits the largest candidate (ties: smallest seed).
//  * Squared distances are monotone in distance, so minimising the
//    squared max-distance with squared threshold is equivalent, and the
//    per-candidate growth can be made incremental: maintain
//    curMax[c] = max squared distance from c to current members.
//    Adding a point only requires curMax[c] = max(curMax[c], d2(c,new)).
//  * MPI: seeds of each outer iteration are partitioned across ranks.
//    Each rank evaluates its seeds on its GPU, periodically pruning
//    seeds that cannot beat the global best (upper bound = number of
//    unclustered points within threshold of the seed) and reducing the
//    global best (max cardinality, tie smallest seed) with MPI_Allreduce.
//    All ranks apply the identical committed cluster, so state stays
//    replicated and deterministic.
//  * CUDA: one thread block per candidate seed evaluates a whole greedy
//    growth cooperatively (256 threads scan candidates, block-reduce the
//    argmin with lowest-index tie-break).  Batches of seeds are launched
//    on the rank's GPU.
//  * OpenMP: host threads submit disjoint seed sub-batches on separate
//    CUDA streams concurrently, and also parallelise host-side scans
//    (best-cluster update, validation diameters, statistics).

#include <algorithm>
#include <chrono>
#include <climits>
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
static constexpr double INF_D = 1e300;

struct Point {
    double x, y;
};

struct Cluster {
    std::vector<int> members;
    int seed_point;
};

static void cudaCheck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        std::fflush(stderr);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

// ---------------------------------------------------------------- data gen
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

inline double dist2_xy(double ax, double ay, double bx, double by) {
    double dx = ax - bx, dy = ay - by;
    return dx * dx + dy * dy;
}

// ------------------------------------------------------------------- CUDA
// Upper bound per seed: #unclustered points within threshold of the seed
// (every member of any cluster seeded there must lie within threshold of
// the seed, so cardinality <= UB). One thread per seed.
__global__ void qtUbKernel(const double* __restrict__ xs,
                           const double* __restrict__ ys,
                           const unsigned char* __restrict__ clustered,
                           const int* __restrict__ seeds,
                           int* __restrict__ ub,
                           int nSeeds, int N, double thr2) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= nSeeds) return;
    int seed = seeds[s];
    double sx = xs[seed], sy = ys[seed];
    int cnt = 0;
    for (int c = 0; c < N; ++c) {
        if (clustered[c]) continue;
        double dx = xs[c] - sx, dy = ys[c] - sy;
        if (dx * dx + dy * dy < thr2) ++cnt;
    }
    ub[s] = cnt;
}

// One block per seed: cooperative greedy growth.
// curMax[slot*N + c] = max squared distance from c to current members
// (INF if clustered / already in this candidate / no longer eligible).
__global__ void __launch_bounds__(256)
qtCandidateKernel(const double* __restrict__ xs,
                  const double* __restrict__ ys,
                  const unsigned char* __restrict__ clustered,
                  const int* __restrict__ seeds,
                  int* __restrict__ cards,
                  double* __restrict__ curMaxAll,
                  int N, double thr2) {
    const int slot = blockIdx.x;
    const int seed = seeds[slot];
    double* curMax = curMaxAll + (size_t)slot * (size_t)N;
    const int tid = threadIdx.x;
    const int B = blockDim.x;
    const double sx = xs[seed], sy = ys[seed];

    for (int c = tid; c < N; c += B) {
        if (clustered[c] || c == seed) {
            curMax[c] = INF_D;
        } else {
            double dx = xs[c] - sx, dy = ys[c] - sy;
            curMax[c] = dx * dx + dy * dy;
        }
    }
    __syncthreads();

    __shared__ double sVal[32];
    __shared__ int sIdx[32];
    __shared__ double bVal;
    __shared__ int bIdx;

    int count = 1;
    while (true) {
        // Local argmin (value, then smallest index).
        double bestVal = INF_D;
        int bestIdx = INT_MAX;
        for (int c = tid; c < N; c += B) {
            double v = curMax[c];
            if (v < bestVal || (v == bestVal && c < bestIdx)) {
                bestVal = v; bestIdx = c;
            }
        }
        // Warp reduction.
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            double ov = __shfl_down_sync(0xffffffffu, bestVal, off);
            int oi = __shfl_down_sync(0xffffffffu, bestIdx, off);
            if (ov < bestVal || (ov == bestVal && oi < bestIdx)) {
                bestVal = ov; bestIdx = oi;
            }
        }
        const int lane = tid & 31;
        const int warp = tid >> 5;
        if (lane == 0) { sVal[warp] = bestVal; sIdx[warp] = bestIdx; }
        __syncthreads();
        if (warp == 0) {
            const int nWarp = B >> 5;
            if (lane < nWarp) { bestVal = sVal[lane]; bestIdx = sIdx[lane]; }
            else { bestVal = INF_D; bestIdx = INT_MAX; }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                double ov = __shfl_down_sync(0xffffffffu, bestVal, off);
                int oi = __shfl_down_sync(0xffffffffu, bestIdx, off);
                if (ov < bestVal || (ov == bestVal && oi < bestIdx)) {
                    bestVal = ov; bestIdx = oi;
                }
            }
            if (lane == 0) { bVal = bestVal; bIdx = bestIdx; }
        }
        __syncthreads();
        if (bIdx == INT_MAX || bVal >= thr2) break;
        ++count;
        const double px = xs[bIdx], py = ys[bIdx];
        // Incremental update; candidates already >= thr2 stay ineligible.
        for (int c = tid; c < N; c += B) {
            double cur = curMax[c];
            if (cur >= thr2) continue;
            double dx = xs[c] - px, dy = ys[c] - py;
            double d2 = dx * dx + dy * dy;
            if (d2 > cur) curMax[c] = d2;
        }
        if (tid == 0) curMax[bIdx] = INF_D;
        __syncthreads();
    }
    if (tid == 0) cards[slot] = count;
}

struct GpuContext {
    int rank = 0;
    int deviceIdx = 0;
    int nStreams = 4;
    int subBatch = 32;                 // seeds per launch, per stream
    int N = 0;
    double *xs = nullptr, *ys = nullptr;
    unsigned char* clDev = nullptr;
    int *ubSeedsDev = nullptr, *ubDev = nullptr;
    int *seedsDev = nullptr, *cardsDev = nullptr;
    double* curMaxDev = nullptr;
    int *hSeeds = nullptr, *hCards = nullptr;   // pinned, per stream
    cudaStream_t streams[8] = {};
    cudaStream_t stream0 = nullptr;

    void init(const std::vector<Point>& points, int rank_) {
        rank = rank_;
        N = (int)points.size();
        int devCount = 0;
        cudaCheck(cudaGetDeviceCount(&devCount), "getDeviceCount");
        if (devCount <= 0) {
            std::fprintf(stderr, "No CUDA device available\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        int dev = ((rank % devCount) + devCount) % devCount;
        deviceIdx = dev;
        cudaCheck(cudaSetDevice(dev), "setDevice");

        // ~8 MiB of curMax per stream bounds the sub-batch.
        long long elemsPerStream = (8LL << 20) / (long long)sizeof(double);
        subBatch = (int)std::max(1LL, std::min(64LL, elemsPerStream / std::max(1, N)));
        nStreams = 4;

        std::vector<double> hx(N), hy(N);
        for (int i = 0; i < N; ++i) { hx[i] = points[i].x; hy[i] = points[i].y; }
        cudaCheck(cudaMalloc(&xs, sizeof(double) * N), "malloc xs");
        cudaCheck(cudaMalloc(&ys, sizeof(double) * N), "malloc ys");
        cudaCheck(cudaMalloc(&clDev, N), "malloc clustered");
        cudaCheck(cudaMalloc(&ubSeedsDev, sizeof(int) * N), "malloc ubSeeds");
        cudaCheck(cudaMalloc(&ubDev, sizeof(int) * N), "malloc ub");
        cudaCheck(cudaMalloc(&seedsDev, sizeof(int) * (size_t)nStreams * subBatch), "malloc seeds");
        cudaCheck(cudaMalloc(&cardsDev, sizeof(int) * (size_t)nStreams * subBatch), "malloc cards");
        cudaCheck(cudaMalloc(&curMaxDev,
                             sizeof(double) * (size_t)nStreams * subBatch * (size_t)N),
                  "malloc curMax");
        cudaCheck(cudaHostAlloc(&hSeeds, sizeof(int) * (size_t)nStreams * subBatch,
                                cudaHostAllocDefault), "hostAlloc seeds");
        cudaCheck(cudaHostAlloc(&hCards, sizeof(int) * (size_t)nStreams * subBatch,
                                cudaHostAllocDefault), "hostAlloc cards");
        cudaCheck(cudaMemcpy(xs, hx.data(), sizeof(double) * N, cudaMemcpyHostToDevice), "cpy xs");
        cudaCheck(cudaMemcpy(ys, hy.data(), sizeof(double) * N, cudaMemcpyHostToDevice), "cpy ys");
        cudaCheck(cudaStreamCreateWithFlags(&stream0, cudaStreamNonBlocking), "stream0");
        for (int i = 0; i < nStreams; ++i)
            cudaCheck(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking), "streams");

        // Warm-up (first launch / module load) outside the timed region.
        unsigned char* zero = nullptr;
        cudaCheck(cudaMalloc(&zero, N), "malloc warmup");
        cudaCheck(cudaMemset(zero, 0, N), "memset warmup");
        hSeeds[0] = 0;
        cudaCheck(cudaMemcpyAsync(seedsDev, hSeeds, sizeof(int), cudaMemcpyHostToDevice, stream0), "warmup cpy");
        qtCandidateKernel<<<1, 256, 0, stream0>>>(xs, ys, zero, seedsDev, cardsDev, curMaxDev,
                                                   N, 4.0);
        cudaCheck(cudaStreamSynchronize(stream0), "warmup sync");
        cudaFree(zero);
    }
};

// Each OpenMP thread copies its sub-batch results back inside its loop
// (pinned buffers are per-stream, and the stream is synced before reuse).
static void evaluateBatch(GpuContext& g, const int* seeds, int nSeeds, int* cardsOut,
                           double thr2) {
    int nt = std::min(g.nStreams, std::max(1, nSeeds));
    #pragma omp parallel num_threads(nt)
    {
        // CUDA device selection is per host thread; OpenMP workers do not
        // inherit the master's device, so set it explicitly in each thread.
        cudaCheck(cudaSetDevice(g.deviceIdx), "setDevice omp");
        int tid = omp_get_thread_num();
        int lo = (int)((long long)nSeeds * tid / nt);
        int hi = (int)((long long)nSeeds * (tid + 1) / nt);
        cudaStream_t st = g.streams[tid];
        int* myHSeeds = g.hSeeds + (size_t)tid * g.subBatch;
        int* myHCards = g.hCards + (size_t)tid * g.subBatch;
        int* mySeedsDev = g.seedsDev + (size_t)tid * g.subBatch;
        int* myCardsDev = g.cardsDev + (size_t)tid * g.subBatch;
        double* myCur = g.curMaxDev + (size_t)tid * g.subBatch * (size_t)g.N;
        for (int s = lo; s < hi; s += g.subBatch) {
            int sz = std::min(g.subBatch, hi - s);
            std::memcpy(myHSeeds, seeds + s, sizeof(int) * sz);
            cudaCheck(cudaMemcpyAsync(mySeedsDev, myHSeeds, sizeof(int) * sz,
                                      cudaMemcpyHostToDevice, st), "batch seeds");
            qtCandidateKernel<<<sz, 256, 0, st>>>(g.xs, g.ys, g.clDev, mySeedsDev, myCardsDev,
                                                   myCur, g.N, thr2);
            cudaCheck(cudaGetLastError(), "launch candidate");
            cudaCheck(cudaMemcpyAsync(myHCards, myCardsDev, sizeof(int) * sz,
                                      cudaMemcpyDeviceToHost, st), "batch cards");
            cudaCheck(cudaStreamSynchronize(st), "batch sync");
            std::memcpy(cardsOut + s, myHCards, sizeof(int) * sz);
        }
    }
    (void)g;
}

// ------------------------------------------------------- best cluster growth
// Recompute the winning seed's members with the same incremental rule
// used on the GPU (identical argmin order and tie-breaking).
static std::vector<int> growCluster(int seed, const std::vector<unsigned char>& clustered,
                                    const std::vector<Point>& points, double thr2) {
    const int N = (int)points.size();
    std::vector<double> curMax(N, INF_D);
    double sx = points[seed].x, sy = points[seed].y;
    for (int c = 0; c < N; ++c)
        if (!clustered[c] && c != seed) curMax[c] = dist2_xy(points[c].x, points[c].y, sx, sy);
    std::vector<int> members;
    members.reserve(64);
    members.push_back(seed);
    while (true) {
        double bestVal = INF_D;
        int bestIdx = -1;
        for (int c = 0; c < N; ++c) {
            double v = curMax[c];
            if (v < bestVal) { bestVal = v; bestIdx = c; }  // ascending c => lowest-index tie-break
        }
        if (bestIdx < 0 || bestVal >= thr2) break;
        members.push_back(bestIdx);
        double px = points[bestIdx].x, py = points[bestIdx].y;
        #pragma omp parallel for schedule(static) if(N > 8192)
        for (int c = 0; c < N; ++c) {
            if (curMax[c] >= thr2) continue;
            double d2 = dist2_xy(points[c].x, points[c].y, px, py);
            if (d2 > curMax[c]) curMax[c] = d2;
        }
        curMax[bestIdx] = INF_D;
    }
    return members;
}

// -------------------------------------------------------------- QT clustering
static std::vector<Cluster> qtClustering(GpuContext& g, const std::vector<Point>& points,
                                         double threshold, int rank, int world) {
    const int N = (int)points.size();
    const double thr2 = threshold * threshold;
    std::vector<unsigned char> clustered(N, 0);
    std::vector<int> unclustered;
    unclustered.reserve(N);
    for (int i = 0; i < N; ++i) unclustered.push_back(i);
    std::vector<Cluster> clusters;
    std::vector<int> ubHost(N);

    while (!unclustered.empty()) {
        // ---- partition seeds across MPI ranks (contiguous, balanced)
        const int S = (int)unclustered.size();
        int lo = (int)((long long)S * rank / world);
        int hi = (int)((long long)S * (rank + 1) / world);
        std::vector<int> localSeeds(unclustered.begin() + lo, unclustered.begin() + hi);

        // ---- upload clustered flags, compute UBs for local seeds
        cudaCheck(cudaMemcpyAsync(g.clDev, clustered.data(), N, cudaMemcpyHostToDevice,
                                  g.stream0), "upload clustered");
        struct SeedUB { int seed; int ub; };
        std::vector<SeedUB> cand;
        cand.reserve(localSeeds.size());
        if (!localSeeds.empty()) {
            cudaCheck(cudaMemcpyAsync(g.ubSeedsDev, localSeeds.data(),
                                      sizeof(int) * localSeeds.size(),
                                      cudaMemcpyHostToDevice, g.stream0), "upload seeds");
            int grid = (int)((localSeeds.size() + 255) / 256);
            qtUbKernel<<<grid, 256, 0, g.stream0>>>(g.xs, g.ys, g.clDev, g.ubSeedsDev,
                                                     g.ubDev, (int)localSeeds.size(), N, thr2);
            cudaCheck(cudaGetLastError(), "launch ub");
            cudaCheck(cudaMemcpyAsync(ubHost.data(), g.ubDev,
                                      sizeof(int) * localSeeds.size(),
                                      cudaMemcpyDeviceToHost, g.stream0), "download ub");
            cudaCheck(cudaStreamSynchronize(g.stream0), "ub sync");
            for (size_t i = 0; i < localSeeds.size(); ++i)
                cand.push_back({localSeeds[i], ubHost[i]});
        }
        // Highest UB first: finds a strong best early, enabling pruning.
        std::sort(cand.begin(), cand.end(), [](const SeedUB& a, const SeedUB& b) {
            if (a.ub != b.ub) return a.ub > b.ub;
            return a.seed < b.seed;
        });

        // ---- evaluate in rounds; every rank joins every reduction.
        int globalBestCard = -1;
        int globalBestSeed = INT_MAX;
        size_t pos = 0;
        constexpr int BATCH = 64;
        while (true) {
            // Build this round's batch, permanently skipping seeds that
            // cannot beat the global best (UB < best, or UB == best with
            // a larger seed than the incumbent winner).
            std::vector<int> batch;
            batch.reserve(BATCH);
            while (pos < cand.size() && (int)batch.size() < BATCH) {
                const SeedUB& e = cand[pos];
                bool viable = (e.ub > globalBestCard) ||
                              (e.ub == globalBestCard && e.seed < globalBestSeed);
                ++pos;
                if (viable) batch.push_back(e.seed);
            }
            int localBestCard = -1, localBestSeed = INT_MAX;
            if (!batch.empty()) {
                std::vector<int> cards(batch.size(), -1);
                evaluateBatch(g, batch.data(), (int)batch.size(), cards.data(), thr2);
                for (size_t i = 0; i < batch.size(); ++i) {
                    int c = cards[i], s = batch[i];
                    if (c > localBestCard || (c == localBestCard && s < localBestSeed)) {
                        localBestCard = c; localBestSeed = s;
                    }
                }
            }
            // Global best: max cardinality, tie smallest seed.
            int gCard = localBestCard;
            MPI_Allreduce(&localBestCard, &gCard, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
            int mySeedForMax = (localBestCard == gCard && gCard >= 0) ? localBestSeed : INT_MAX;
            int gSeed = mySeedForMax;
            MPI_Allreduce(&mySeedForMax, &gSeed, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
            if (gCard > globalBestCard ||
                (gCard == globalBestCard && gSeed < globalBestSeed)) {
                globalBestCard = gCard;
                globalBestSeed = gSeed;
            }
            // Any viable work left anywhere? (same answer on all ranks)
            int myRemain = 0;
            for (size_t i = pos; i < cand.size(); ++i) {
                if (cand[i].ub > globalBestCard ||
                    (cand[i].ub == globalBestCard && cand[i].seed < globalBestSeed)) {
                    myRemain = 1; break;
                }
            }
            int anyRemain = 0;
            MPI_Allreduce(&myRemain, &anyRemain, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
            if (!anyRemain) break;
        }

        if (globalBestSeed == INT_MAX || globalBestCard <= 0) break;

        Cluster cluster;
        cluster.seed_point = globalBestSeed;
        cluster.members = growCluster(globalBestSeed, clustered, points, thr2);
        // Sanity: host growth must match the GPU-evaluated cardinality.
        // (If they ever diverged, host growth is the semantic reference.)
        clusters.push_back(cluster);
        for (int m : cluster.members) clustered[m] = 1;
        std::vector<int> rest;
        rest.reserve(unclustered.size());
        for (int idx : unclustered) if (!clustered[idx]) rest.push_back(idx);
        unclustered.swap(rest);
    }
    return clusters;
}

// ---------------------------------------------------------------- validation
bool validateClusters(const std::vector<Cluster>& clusters,
                      const std::vector<Point>& points,
                      const double threshold) {
    bool valid = true;
    printf("Validating clusters:\n");
    std::vector<double> diameters(clusters.size(), 0.0);
    #pragma omp parallel for schedule(dynamic, 1) if(clusters.size() > 16)
    for (size_t c = 0; c < clusters.size(); ++c) {
        const auto& cluster = clusters[c];
        double md = 0.0;
        for (size_t i = 0; i < cluster.members.size(); ++i)
            for (size_t j = i + 1; j < cluster.members.size(); ++j) {
                double d = distance(points[cluster.members[i]], points[cluster.members[j]]);
                md = std::max(md, d);
            }
        diameters[c] = md;
    }
    for (size_t c = 0; c < clusters.size(); ++c) {
        double max_diameter = diameters[c];
        if (c < 10)
            printf("  Cluster %zu: size=%zu, seed=%d, diameter=%.4f\n",
                   c, clusters[c].members.size(), clusters[c].seed_point, max_diameter);
        if (max_diameter > threshold * 1.001) {
            printf("ERROR: Cluster %zu has diameter %.4f > threshold %.4f\n",
                   c, max_diameter, threshold);
            valid = false;
        }
    }
    std::vector<int> membership(points.size(), -1);
    for (size_t c = 0; c < clusters.size(); ++c)
        for (size_t i = 0; i < clusters[c].members.size(); ++i) {
            int member = clusters[c].members[i];
            if (membership[member] >= 0) {
                printf("ERROR: Point %d appears in multiple clusters (%d and %zu)\n",
                       member, membership[member], c);
                valid = false;
            }
            membership[member] = (int)c;
        }
    int clustered_count = 0;
    for (size_t i = 0; i < membership.size(); ++i) if (membership[i] >= 0) clustered_count++;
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
    const bool master = (rank == 0);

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
            if (master) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (master) { printf("Unknown option: %s\n", argv[i]); printUsage(argv[0]); }
            MPI_Finalize();
            return 1;
        }
    }
    if (num_points <= 0 || threshold <= 0.0) {
        if (master)
            printf("Error: Invalid parameters (num_points=%d, threshold=%.2f)\n",
                   num_points, threshold);
        MPI_Finalize();
        return 1;
    }

    if (master) {
        printf("QT Clustering Benchmark\n");
        printf("Number of points: %d\n", num_points);
        printf("Distance threshold: %.2f\n", threshold);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    std::vector<Point> points(num_points);
    generateSyntheticData(points, num_points);  // deterministic: identical on all ranks

    GpuContext g;
    g.init(points, rank);
    // Warm up MPI collective path too.
    int dummy = rank;
    MPI_Allreduce(&dummy, &dummy, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

    auto cluster_start = std::chrono::high_resolution_clock::now();
    const std::vector<Cluster> clusters = qtClustering(g, points, threshold, rank, world);
    // Ensure all GPU work finished before stopping the clock (on master).
    cudaCheck(cudaDeviceSynchronize(), "final sync");
    MPI_Barrier(MPI_COMM_WORLD);
    auto cluster_end = std::chrono::high_resolution_clock::now();
    auto cluster_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        cluster_end - cluster_start);
    long local_cluster_ms = cluster_time.count(), max_cluster_ms = 0;
    MPI_Reduce(&local_cluster_ms, &max_cluster_ms, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    if (master) cluster_time = std::chrono::milliseconds(max_cluster_ms);

    int exitCode = 0;
    if (master) {
        printf("Clustering time: %ld ms\n", cluster_time.count());
        printf("Clusters found: %zu\n", clusters.size());

        int total_clustered = 0;
        int max_cluster_size = 0;
        #pragma omp parallel for reduction(+:total_clustered) reduction(max:max_cluster_size)
        for (size_t i = 0; i < clusters.size(); ++i) {
            int sz = (int)clusters[i].members.size();
            total_clustered += sz;
            if (sz > max_cluster_size) max_cluster_size = sz;
        }
        const double avg_cluster_size = clusters.empty() ? 0.0 :
            (double)total_clustered / (double)clusters.size();
        printf("Points clustered: %d / %d (%.1f%%)\n",
               total_clustered, num_points, 100.0 * total_clustered / num_points);
        printf("Average cluster size: %.2f\n", avg_cluster_size);
        printf("Maximum cluster size: %d\n", max_cluster_size);
        const double time_sec = cluster_time.count() / 1000.0;
        const double clusters_per_sec = clusters.size() / time_sec;
        const double points_per_sec = num_points / time_sec;
        printf("Performance: %.1f clusters/s, %.1f points/s\n",
               clusters_per_sec, points_per_sec);
    }

    if (printResults && master) {
        std::vector<double> membershipData;
        membershipData.reserve(num_points);
        std::vector<int> membership(num_points, -1);
        for (size_t c = 0; c < clusters.size(); ++c)
            for (size_t i = 0; i < clusters[c].members.size(); ++i)
                membership[clusters[c].members[i]] = (int)c;
        for (int m : membership) membershipData.push_back((double)m);
        print_results(membershipData, "ClusterMembership");
    }

    if (validate && master) {
        const bool valid = validateClusters(clusters, points, threshold);
        printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
        exitCode = valid ? 0 : 1;
    }

    MPI_Finalize();
    return exitCode;
}
