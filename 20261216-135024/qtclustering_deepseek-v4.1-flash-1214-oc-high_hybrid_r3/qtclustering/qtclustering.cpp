// QT Clustering Benchmark - Hybrid MPI + OpenMP + CUDA Version
//
// QT (Quality Threshold) clustering builds clusters by starting with a seed
// point and iteratively adding the closest point that keeps the cluster
// diameter below a threshold.
//
// Parallelization strategy:
//   - MPI partitions the candidate seeds of every clustering round across
//     ranks, and reduces/broadcasts the winning cluster.
//   - OpenMP evaluates a subset of each rank's seeds on the CPU threads.
//   - CUDA evaluates the remaining seeds on the GPU in parallel (one block
//     per seed), using a precomputed pairwise distance matrix.
// The candidate-cluster evaluation for a seed is sequential by definition,
// but the incremental maximum-distance update is O(N) per added point and
// exactly reproduces the original distance/max arithmetic.

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sched.h>
#include <vector>

#include <mpi.h>
#include <omp.h>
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

struct SeedResult {
    int cardinality = 0;
    int seed = INT_MAX;
    std::vector<int> members;
};

inline void considerResult(SeedResult& best, int cardinality, int seed,
                           const std::vector<int>& members) {
    if (cardinality > best.cardinality ||
        (cardinality == best.cardinality && seed < best.seed)) {
        best.cardinality = cardinality;
        best.seed = seed;
        best.members = members;
    }
}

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


static std::vector<int> readAllowedCpus() {
    const char* paths[] = {
        "/sys/fs/cgroup/cpuset.cpus.effective",
        "/sys/fs/cgroup/cpuset/cpuset.effective_cpus",
        "/sys/devices/system/cpu/online"
    };
    std::vector<int> cpus;
    for (const char* path : paths) {
        FILE* fp = std::fopen(path, "r");
        if (!fp) continue;
        char buf[4096];
        if (!std::fgets(buf, sizeof(buf), fp)) {
            std::fclose(fp);
            continue;
        }
        std::fclose(fp);
        char* p = buf;
        while (*p) {
            while (*p == ' ' || *p == ',' || *p == '\n' || *p == '\t') ++p;
            if (!*p) break;
            char* end = nullptr;
            long a = std::strtol(p, &end, 10);
            if (end == p) break;
            long b = a;
            p = end;
            if (*p == '-') {
                ++p;
                b = std::strtol(p, &end, 10);
                p = end;
            }
            if (a >= 0 && b >= a) {
                if (b >= CPU_SETSIZE) b = CPU_SETSIZE - 1;
                for (long c = a; c <= b; ++c) cpus.push_back(static_cast<int>(c));
            }
        }
        if (!cpus.empty()) break;
    }
    return cpus;
}

static int setupCpuAffinityAndThreads(int localRank, int localSize, int maxThreads) {
    std::vector<int> cpus = readAllowedCpus();
    int assigned = 0;
    if (!cpus.empty() && localSize > 0) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        for (size_t i = 0; i < cpus.size(); ++i) {
            if (static_cast<int>(i % static_cast<size_t>(localSize)) == localRank) {
                CPU_SET(cpus[i], &mask);
                ++assigned;
            }
        }
        if (assigned > 0) {
            if (sched_setaffinity(0, sizeof(mask), &mask) != 0) {
                assigned = 0;
            }
        }
    }
    int threads = assigned > 0 ? assigned : omp_get_max_threads();
    if (maxThreads > 0 && threads > maxThreads) threads = maxThreads;
    const char* env = std::getenv("OMP_NUM_THREADS");
    if (env) {
        const int v = atoi(env);
        if (v > 0 && v < threads) threads = v;
    }
    if (threads < 1) threads = 1;
    omp_set_num_threads(threads);
    return threads;
}

// ---------------------------------------------------------------------------
// CUDA implementation
// ---------------------------------------------------------------------------

__global__ void buildDistanceMatrixKernel(const double* __restrict__ px,
                                          const double* __restrict__ py,
                                          double* __restrict__ mat,
                                          const int N) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y * blockDim.y + threadIdx.y;
    if (m >= N || c >= N) return;
    const double dx = px[c] - px[m];
    const double dy = py[c] - py[m];
    mat[static_cast<size_t>(m) * N + c] = sqrt(dx * dx + dy * dy);
}

__device__ inline bool betterBest(double val, int idx, double bestVal, int bestIdx) {
    return (val < bestVal) ||
           (val == bestVal && bestIdx != INT_MAX && idx < bestIdx);
}

template <bool USE_MATRIX>
__global__ void clusterBatchKernel(const double* __restrict__ mat,
                                   const double* __restrict__ px,
                                   const double* __restrict__ py,
                                   const unsigned char* __restrict__ clustered,
                                   const double threshold,
                                   const int N,
                                   const int numSeeds,
                                   const int* __restrict__ seeds,
                                   double* __restrict__ maxDist,
                                   unsigned char* __restrict__ inCluster,
                                   int* __restrict__ members,
                                   int* __restrict__ memberCounts) {
    const int s = blockIdx.x;
    if (s >= numSeeds) return;

    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int seed = seeds[s];

    double* md = maxDist + static_cast<size_t>(s) * N;
    unsigned char* ic = inCluster + static_cast<size_t>(s) * N;
    int* mem = members + static_cast<size_t>(s) * N;

    for (int c = tid; c < N; c += nthreads) {
        ic[c] = 0;
    }
    __syncthreads();

    if (tid == 0) {
        ic[seed] = 1;
        mem[0] = seed;
    }
    __syncthreads();

    __shared__ double sVal[256];
    __shared__ int sIdx[256];

    int count = 1;
    int last = seed;
    bool first = true;

    while (count < N) {
        double bestVal = threshold;
        int bestIdx = INT_MAX;

        for (int c = tid; c < N; c += nthreads) {
            if (clustered[c] || ic[c]) continue;

            double d;
            if (USE_MATRIX) {
                d = mat[static_cast<size_t>(last) * N + c];
            } else {
                const double dx = px[c] - px[last];
                const double dy = py[c] - py[last];
                d = sqrt(dx * dx + dy * dy);
            }

            double val = d;
            if (!first && md[c] > val) val = md[c];
            md[c] = val;

            if (betterBest(val, c, bestVal, bestIdx)) {
                bestVal = val;
                bestIdx = c;
            }
        }

        sVal[tid] = bestVal;
        sIdx[tid] = bestIdx;
        __syncthreads();

        for (int offset = nthreads >> 1; offset > 0; offset >>= 1) {
            if (tid < offset) {
                const double ov = sVal[tid + offset];
                const int oi = sIdx[tid + offset];
                if (betterBest(ov, oi, sVal[tid], sIdx[tid])) {
                    sVal[tid] = ov;
                    sIdx[tid] = oi;
                }
            }
            __syncthreads();
        }

        const int chosen = sIdx[0];
        if (chosen == INT_MAX) break;

        if (tid == 0) {
            ic[chosen] = 1;
            mem[count] = chosen;
        }
        count++;
        last = chosen;
        first = false;
        __syncthreads();
    }

    if (tid == 0) {
        memberCounts[s] = count;
    }
}

struct GpuContext {
    bool available = false;
    bool hasMatrix = false;
    int N = 0;
    int maxBatch = 0;
    int blockSize = 256;

    double* d_px = nullptr;
    double* d_py = nullptr;
    double* d_matrix = nullptr;
    unsigned char* d_clustered = nullptr;
    double* d_maxDist = nullptr;
    unsigned char* d_inCluster = nullptr;
    int* d_members = nullptr;
    int* d_counts = nullptr;
    int* d_seeds = nullptr;
};

void destroyGpu(GpuContext& g) {
    if (g.d_px) cudaFree(g.d_px);
    if (g.d_py) cudaFree(g.d_py);
    if (g.d_matrix) cudaFree(g.d_matrix);
    if (g.d_clustered) cudaFree(g.d_clustered);
    if (g.d_maxDist) cudaFree(g.d_maxDist);
    if (g.d_inCluster) cudaFree(g.d_inCluster);
    if (g.d_members) cudaFree(g.d_members);
    if (g.d_counts) cudaFree(g.d_counts);
    if (g.d_seeds) cudaFree(g.d_seeds);
    g = GpuContext();
}

void initGpu(GpuContext& g, const std::vector<Point>& points, int N, int localRank) {
    int devCount = 0;
    if (cudaGetDeviceCount(&devCount) != cudaSuccess || devCount <= 0) {
        cudaGetLastError();
        return;
    }
    if (cudaSetDevice(localRank % devCount) != cudaSuccess) {
        cudaGetLastError();
        return;
    }

    g.N = N;

    std::vector<double> hx(N), hy(N);
    for (int i = 0; i < N; ++i) {
        hx[i] = points[i].x;
        hy[i] = points[i].y;
    }

    if (cudaMalloc(&g.d_px, static_cast<size_t>(N) * sizeof(double)) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    if (cudaMalloc(&g.d_py, static_cast<size_t>(N) * sizeof(double)) != cudaSuccess) {
        cudaGetLastError();
        destroyGpu(g);
        return;
    }
    cudaMemcpy(g.d_px, hx.data(), static_cast<size_t>(N) * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(g.d_py, hy.data(), static_cast<size_t>(N) * sizeof(double), cudaMemcpyHostToDevice);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        cudaGetLastError();
        destroyGpu(g);
        return;
    }

    size_t freeMem = 0, totalMem = 0;
    cudaMemGetInfo(&freeMem, &totalMem);

    const size_t matrixBytes = static_cast<size_t>(N) * static_cast<size_t>(N) * sizeof(double);
    if (matrixBytes > 0 && matrixBytes <= freeMem / 2) {
        if (cudaMalloc(&g.d_matrix, matrixBytes) == cudaSuccess) {
            dim3 block(16, 16);
            dim3 grid((N + block.x - 1) / block.x, (N + block.y - 1) / block.y);
            buildDistanceMatrixKernel<<<grid, block>>>(g.d_px, g.d_py, g.d_matrix, N);
            if (cudaDeviceSynchronize() == cudaSuccess) {
                g.hasMatrix = true;
            } else {
                cudaGetLastError();
                cudaFree(g.d_matrix);
                g.d_matrix = nullptr;
                g.hasMatrix = false;
            }
        } else {
            cudaGetLastError();
        }
    }

    cudaMemGetInfo(&freeMem, &totalMem);
    const size_t perSeed = static_cast<size_t>(N) *
                           (sizeof(double) + sizeof(unsigned char) + sizeof(int)) +
                           sizeof(int);
    size_t budget = freeMem / 4;
    int maxBatch = static_cast<int>(budget / std::max<size_t>(perSeed, 1));
    if (maxBatch < 1) maxBatch = 1;
    if (maxBatch > 512) maxBatch = 512;
    g.maxBatch = maxBatch;

    const size_t b = static_cast<size_t>(maxBatch);
    bool ok = true;
    if (cudaMalloc(&g.d_clustered, static_cast<size_t>(N) * sizeof(unsigned char)) != cudaSuccess) ok = false;
    if (ok && cudaMalloc(&g.d_maxDist, b * N * sizeof(double)) != cudaSuccess) ok = false;
    if (ok && cudaMalloc(&g.d_inCluster, b * N * sizeof(unsigned char)) != cudaSuccess) ok = false;
    if (ok && cudaMalloc(&g.d_members, b * N * sizeof(int)) != cudaSuccess) ok = false;
    if (ok && cudaMalloc(&g.d_counts, b * sizeof(int)) != cudaSuccess) ok = false;
    if (ok && cudaMalloc(&g.d_seeds, b * sizeof(int)) != cudaSuccess) ok = false;

    if (!ok) {
        cudaGetLastError();
        destroyGpu(g);
        return;
    }

    std::vector<unsigned char> zeros(static_cast<size_t>(N), 0);
    cudaMemcpy(g.d_clustered, zeros.data(), static_cast<size_t>(N) * sizeof(unsigned char),
               cudaMemcpyHostToDevice);
    int zeroSeed = 0;
    cudaMemcpy(g.d_seeds, &zeroSeed, sizeof(int), cudaMemcpyHostToDevice);
    if (g.hasMatrix) {
        clusterBatchKernel<true><<<1, g.blockSize>>>(
            g.d_matrix, g.d_px, g.d_py, g.d_clustered, 0.0, N, 1,
            g.d_seeds, g.d_maxDist, g.d_inCluster, g.d_members, g.d_counts);
    } else {
        clusterBatchKernel<false><<<1, g.blockSize>>>(
            g.d_matrix, g.d_px, g.d_py, g.d_clustered, 0.0, N, 1,
            g.d_seeds, g.d_maxDist, g.d_inCluster, g.d_members, g.d_counts);
    }
    cudaDeviceSynchronize();
    cudaGetLastError();
    g.available = true;
}

struct GpuBatchHandle {
    int batchSize = 0;
    int offset = 0;
    bool launched = false;
};

void launchGpuBatch(GpuContext& g,
                    const std::vector<int>& seeds,
                    int offset,
                    const unsigned char* clustered,
                    double threshold,
                    int worldSize,
                    int worldRank) {
    const int N = g.N;
    int B = static_cast<int>(seeds.size()) - offset;
    if (B > g.maxBatch) B = g.maxBatch;

    (void)worldSize;
    (void)worldRank;
    cudaMemcpy(g.d_clustered, clustered, static_cast<size_t>(N) * sizeof(unsigned char),
               cudaMemcpyHostToDevice);

    cudaMemcpy(g.d_seeds, seeds.data() + offset, static_cast<size_t>(B) * sizeof(int),
               cudaMemcpyHostToDevice);

    if (g.hasMatrix) {
        clusterBatchKernel<true><<<B, g.blockSize>>>(
            g.d_matrix, g.d_px, g.d_py, g.d_clustered, threshold, N, B,
            g.d_seeds, g.d_maxDist, g.d_inCluster, g.d_members, g.d_counts);
    } else {
        clusterBatchKernel<false><<<B, g.blockSize>>>(
            g.d_matrix, g.d_px, g.d_py, g.d_clustered, threshold, N, B,
            g.d_seeds, g.d_maxDist, g.d_inCluster, g.d_members, g.d_counts);
    }
}

void finishGpuBatch(GpuContext& g,
                    const std::vector<int>& seeds,
                    int offset,
                    int B,
                    SeedResult& rankBest) {
    const int N = g.N;
    std::vector<int> counts(B);
    cudaMemcpy(counts.data(), g.d_counts, static_cast<size_t>(B) * sizeof(int),
               cudaMemcpyDeviceToHost);

    int bestJ = -1;
    int bestCard = 0;
    int bestSeed = INT_MAX;
    for (int j = 0; j < B; ++j) {
        const int card = counts[j];
        const int seed = seeds[offset + j];
        if (card > bestCard || (card == bestCard && seed < bestSeed)) {
            bestCard = card;
            bestSeed = seed;
            bestJ = j;
        }
    }

    if (bestJ >= 0 &&
        (bestCard > rankBest.cardinality ||
         (bestCard == rankBest.cardinality && bestSeed < rankBest.seed))) {
        std::vector<int> members(bestCard);
        cudaMemcpy(members.data(), g.d_members + static_cast<size_t>(bestJ) * N,
                   static_cast<size_t>(bestCard) * sizeof(int), cudaMemcpyDeviceToHost);
        rankBest.cardinality = bestCard;
        rankBest.seed = bestSeed;
        rankBest.members = std::move(members);
    }
}

// ---------------------------------------------------------------------------
// OpenMP CPU implementation
// ---------------------------------------------------------------------------

void cpuProcessSeeds(const std::vector<int>& seeds,
                     const std::vector<Point>& points,
                     const std::vector<unsigned char>& clustered,
                     const double threshold,
                     const int N,
                     SeedResult& outBest) {
    if (seeds.empty()) return;

    const int nthreads = omp_get_max_threads();
    std::vector<SeedResult> threadBest(nthreads);

    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        std::vector<double> md(N);
        std::vector<unsigned char> inCluster(N);
        SeedResult b;

        #pragma omp for schedule(dynamic, 4)
        for (long long si = 0; si < static_cast<long long>(seeds.size()); ++si) {
            const int seed = seeds[static_cast<size_t>(si)];

            std::fill(inCluster.begin(), inCluster.end(), static_cast<unsigned char>(0));
            inCluster[seed] = 1;

            std::vector<int> members;
            members.reserve(16);
            members.push_back(seed);

            int last = seed;
            bool first = true;

            while (static_cast<int>(members.size()) < N) {
                double bestVal = threshold;
                int bestIdx = -1;

                for (int c = 0; c < N; ++c) {
                    if (clustered[c] || inCluster[c]) continue;

                    const double d = distance(points[c], points[last]);
                    double val = d;
                    if (!first && md[c] > val) val = md[c];
                    md[c] = val;

                    if (val < bestVal) {
                        bestVal = val;
                        bestIdx = c;
                    }
                }

                if (bestIdx < 0) break;

                inCluster[bestIdx] = 1;
                members.push_back(bestIdx);
                last = bestIdx;
                first = false;
            }

            const int card = static_cast<int>(members.size());
            if (card > b.cardinality ||
                (card == b.cardinality && seed < b.seed)) {
                b.cardinality = card;
                b.seed = seed;
                b.members = members;
            }
        }

        threadBest[tid] = std::move(b);
    }

    for (const auto& tb : threadBest) {
        if (tb.cardinality > 0) {
            considerResult(outBest, tb.cardinality, tb.seed, tb.members);
        }
    }
}

// ---------------------------------------------------------------------------
// Hybrid QT clustering
// ---------------------------------------------------------------------------

std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  const double threshold,
                                  GpuContext& gpu,
                                  int worldRank,
                                  int worldSize) {
    const int N = static_cast<int>(points.size());
    std::vector<unsigned char> clustered(N, 0);
    std::vector<int> unclusteredIndices;
    unclusteredIndices.reserve(N);
    for (int i = 0; i < N; ++i) {
        unclusteredIndices.push_back(i);
    }

    std::vector<Cluster> clusters;

    while (!unclusteredIndices.empty()) {
        const int M = static_cast<int>(unclusteredIndices.size());

        std::vector<int> localSeeds;
        localSeeds.reserve((M + worldSize - 1) / worldSize);
        for (int pos = worldRank; pos < M; pos += worldSize) {
            localSeeds.push_back(unclusteredIndices[static_cast<size_t>(pos)]);
        }

        SeedResult localBest;

        std::vector<int> gpuSeeds;
        std::vector<int> cpuSeeds;
        gpuSeeds.reserve(localSeeds.size());
        cpuSeeds.reserve(localSeeds.size() / 8 + 1);

        const bool gpuUsable = gpu.available && gpu.maxBatch > 0;
        if (!gpuUsable || localSeeds.size() < 8) {
            cpuSeeds = localSeeds;
        } else {
            const size_t L = localSeeds.size();
            const size_t cpuCount = std::max<size_t>(1, L / 64);
            size_t assigned = 0;
            for (size_t i = 0; i < L; ++i) {
                const size_t prev = (i * cpuCount) / L;
                const size_t curr = ((i + 1) * cpuCount) / L;
                if (curr > prev && assigned < cpuCount) {
                    cpuSeeds.push_back(localSeeds[i]);
                    ++assigned;
                } else {
                    gpuSeeds.push_back(localSeeds[i]);
                }
            }
        }

        GpuBatchHandle firstHandle;
        if (!gpuSeeds.empty()) {
            firstHandle.offset = 0;
            firstHandle.batchSize = static_cast<int>(
                std::min<size_t>(gpuSeeds.size(), static_cast<size_t>(gpu.maxBatch)));
            launchGpuBatch(gpu, gpuSeeds, 0, clustered.data(), threshold,
                           worldSize, worldRank);
            firstHandle.launched = true;
        }

        if (!cpuSeeds.empty()) {
            cpuProcessSeeds(cpuSeeds, points, clustered, threshold, N, localBest);
        }

        if (firstHandle.launched) {
            finishGpuBatch(gpu, gpuSeeds, firstHandle.offset, firstHandle.batchSize, localBest);
            for (int offset = firstHandle.batchSize;
                 offset < static_cast<int>(gpuSeeds.size());
                 offset += gpu.maxBatch) {
                const int B = static_cast<int>(
                    std::min<size_t>(gpuSeeds.size() - offset,
                                     static_cast<size_t>(gpu.maxBatch)));
                launchGpuBatch(gpu, gpuSeeds, offset, clustered.data(), threshold,
                               worldSize, worldRank);
                finishGpuBatch(gpu, gpuSeeds, offset, B, localBest);
            }
        }

        uint64_t localKey = 0;
        if (localBest.cardinality > 0) {
            localKey = (static_cast<uint64_t>(static_cast<uint32_t>(localBest.cardinality)) << 32) |
                       static_cast<uint32_t>(0xFFFFFFFFu - static_cast<uint32_t>(localBest.seed));
        }

        uint64_t globalKey = 0;
        MPI_Allreduce(&localKey, &globalKey, 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);

        const int winSeed = static_cast<int>(
            0xFFFFFFFFu - static_cast<uint32_t>(globalKey & 0xFFFFFFFFu));
        const int winCard = static_cast<int>(globalKey >> 32);

        if (winCard <= 0) break;

        auto it = std::lower_bound(unclusteredIndices.begin(), unclusteredIndices.end(), winSeed);
        const int winPos = static_cast<int>(it - unclusteredIndices.begin());
        const int owner = winPos % worldSize;

        std::vector<int> winMembers(static_cast<size_t>(winCard));
        if (worldRank == owner) {
            winMembers = localBest.members;
        }
        if (winCard > 0) {
            MPI_Bcast(winMembers.data(), winCard, MPI_INT, owner, MPI_COMM_WORLD);
        }

        Cluster cluster;
        cluster.seed_point = winSeed;
        cluster.members = std::move(winMembers);
        clusters.push_back(std::move(cluster));

        const std::vector<int>& members = clusters.back().members;
        for (int m : members) {
            clustered[m] = 1;
        }

        unclusteredIndices.erase(
            std::remove_if(unclusteredIndices.begin(), unclusteredIndices.end(),
                           [&clustered](int idx) { return clustered[idx] != 0; }),
            unclusteredIndices.end());
    }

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
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int worldRank = 0;
    int worldSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &worldRank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);

    int localRank = worldRank;
    int localSize = worldSize;
    MPI_Comm localComm = MPI_COMM_NULL;
    if (MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0,
                            MPI_INFO_NULL, &localComm) == MPI_SUCCESS) {
        MPI_Comm_rank(localComm, &localRank);
        MPI_Comm_size(localComm, &localSize);
        MPI_Comm_free(&localComm);
    }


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
            if (worldRank == 0) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (worldRank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    if (num_points <= 0 || threshold <= 0.0) {
        if (worldRank == 0) {
            printf("Error: Invalid parameters (num_points=%d, threshold=%.2f)\n",
                   num_points, threshold);
        }
        MPI_Finalize();
        return 1;
    }

    if (worldRank == 0) {
        printf("QT Clustering Benchmark\n");
        printf("Number of points: %d\n", num_points);
        printf("Distance threshold: %.2f\n", threshold);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    std::vector<Point> points(num_points);
    generateSyntheticData(points, num_points);

    GpuContext gpu;
    MPI_Barrier(MPI_COMM_WORLD);
    const auto cluster_start = std::chrono::high_resolution_clock::now();
    initGpu(gpu, points, num_points, localRank);
    setupCpuAffinityAndThreads(localRank, std::max(1, localSize),
                               gpu.available ? 8 : 32);

    const std::vector<Cluster> clusters =
        qtClustering(points, threshold, gpu, worldRank, worldSize);

    const auto cluster_end = std::chrono::high_resolution_clock::now();
    const long local_cluster_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        cluster_end - cluster_start).count();
    long max_cluster_ms = 0;
    MPI_Reduce(&local_cluster_ms, &max_cluster_ms, 1, MPI_LONG, MPI_MAX,
               0, MPI_COMM_WORLD);

    if (worldRank == 0) {
        const auto cluster_time = std::chrono::milliseconds(max_cluster_ms);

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
    }

    int rc = 0;
    if (validate && worldRank == 0) {
        const bool valid = validateClusters(clusters, points, threshold);
        if (valid) {
            printf("Validation: PASSED\n");
        } else {
            printf("Validation: FAILED\n");
            rc = 1;
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    destroyGpu(gpu);
    MPI_Finalize();
    return rc;
}
