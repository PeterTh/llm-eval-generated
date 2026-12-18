// QT Clustering Benchmark - Hybrid MPI + OpenMP + CUDA Version
//
// QT (Quality Threshold) clustering is an algorithm that builds clusters
// by starting with a seed point and iteratively adding the closest point
// that maintains the cluster's diameter below a threshold.
//
// Parallelization strategy:
//   * MPI distributes candidate seed points across cluster nodes/ranks.
//   * OpenMP drives multiple CUDA streams per rank, each processing a subset
//     of the rank's candidate seeds concurrently.
//   * CUDA evaluates complete candidate clusters (one thread block per seed)
//     using a precomputed device-side pairwise distance matrix.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>
#include <math_constants.h>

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
// CUDA kernels
// ---------------------------------------------------------------------------

__device__ __forceinline__ double device_distance(const double* __restrict__ px,
                                                  const double* __restrict__ py,
                                                  const int a, const int b) {
    const double dx = px[a] - px[b];
    const double dy = py[a] - py[b];
    return sqrt(dx * dx + dy * dy);
}

__global__ void buildDistanceMatrixKernel(const double* __restrict__ px,
                                          const double* __restrict__ py,
                                          const int N,
                                          double* __restrict__ matrix) {
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(N);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int i = static_cast<int>(idx / static_cast<size_t>(N));
        const int j = static_cast<int>(idx % static_cast<size_t>(N));
        matrix[idx] = device_distance(px, py, i, j);
    }
}

// One CUDA block is assigned to one candidate seed point. The block builds
// the full candidate cluster in an incremental fashion: dmax[j] holds the
// maximum distance from candidate j to the current cluster members. Each
// iteration selects the eligible candidate minimizing dmax (ties broken by
// lowest point index), adds it to the cluster, and updates dmax with the new
// member's distances. All comparison rules match the sequential reference.
template <bool USE_MATRIX>
__global__ void evaluateCandidateClustersKernel(
    const double* __restrict__ distMatrix,
    const double* __restrict__ px,
    const double* __restrict__ py,
    const unsigned char* __restrict__ clustered,
    const int* __restrict__ unclustered,
    const int unclusteredBase,
    const int unclusteredStride,
    const int localStart,
    const int N,
    const double threshold,
    double* __restrict__ dmaxBuffer,
    int* __restrict__ membersBuffer,
    int* __restrict__ cardinalityBuffer) {

    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int localIdx = localStart + bid;
    const int pos = unclusteredBase + localIdx * unclusteredStride;
    const int seed = unclustered[pos];

    double* __restrict__ dmax = dmaxBuffer + static_cast<size_t>(bid) * static_cast<size_t>(N);
    int* __restrict__ members = membersBuffer + static_cast<size_t>(bid) * static_cast<size_t>(N);

    const double INF = CUDART_INF;

    for (int j = tid; j < N; j += blockDim.x) {
        double v;
        if (clustered[j] || j == seed) {
            v = INF;
        } else if constexpr (USE_MATRIX) {
            v = distMatrix[static_cast<size_t>(seed) * static_cast<size_t>(N) + static_cast<size_t>(j)];
        } else {
            v = device_distance(px, py, seed, j);
        }
        dmax[j] = v;
    }

    if (tid == 0) {
        members[0] = seed;
    }
    int count = 1;
    __syncthreads();

    __shared__ double sVal[256];
    __shared__ int sIdx[256];

    while (true) {
        double bestVal = INF;
        int bestIdx = N;

        for (int j = tid; j < N; j += blockDim.x) {
            const double v = dmax[j];
            if (v < threshold) {
                if (v < bestVal || (v == bestVal && j < bestIdx)) {
                    bestVal = v;
                    bestIdx = j;
                }
            }
        }

        sVal[tid] = bestVal;
        sIdx[tid] = bestIdx;
        __syncthreads();

        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const double v2 = sVal[tid + stride];
                const int i2 = sIdx[tid + stride];
                if (v2 < sVal[tid] || (v2 == sVal[tid] && i2 < sIdx[tid])) {
                    sVal[tid] = v2;
                    sIdx[tid] = i2;
                }
            }
            __syncthreads();
        }

        const int winner = sIdx[0];
        if (winner == N) {
            break;
        }

        if (tid == 0) {
            members[count] = winner;
        }
        ++count;

        for (int j = tid; j < N; j += blockDim.x) {
            const double cur = dmax[j];
            if (cur < threshold) {
                if (j == winner) {
                    dmax[j] = INF;
                } else {
                    double d;
                    if constexpr (USE_MATRIX) {
                        d = distMatrix[static_cast<size_t>(winner) * static_cast<size_t>(N) + static_cast<size_t>(j)];
                    } else {
                        d = device_distance(px, py, winner, j);
                    }
                    if (d > cur) {
                        dmax[j] = d;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        cardinalityBuffer[bid] = count;
    }
}

// ---------------------------------------------------------------------------
// Hybrid solver state
// ---------------------------------------------------------------------------

struct CandidateResult {
    int cardinality = 0;
    int seed = INT_MAX;
    std::vector<int> members;
};

class QtSolver {
  public:
    QtSolver(const std::vector<Point>& points,
             const double threshold,
             const int mpiRank,
             const int mpiWorld)
        : N_(static_cast<int>(points.size())),
          threshold_(threshold),
          rank_(mpiRank),
          world_(mpiWorld) {
        int deviceCount = 0;
        cudaGetDeviceCount(&deviceCount);
        if (deviceCount <= 0) {
            fprintf(stderr, "ERROR: No CUDA device available\n");
            deviceId_ = 0;
        } else {
            deviceId_ = rank_ % deviceCount;
        }
        cudaSetDevice(deviceId_);

        int maxThreads = omp_get_max_threads();
        if (maxThreads < 1) maxThreads = 1;
        if (maxThreads > 8) maxThreads = 8;
        numStreams_ = maxThreads;

        batchSize_ = std::min(64, std::max(1, 262144 / std::max(1, N_)));

        std::vector<double> hx(static_cast<size_t>(N_));
        std::vector<double> hy(static_cast<size_t>(N_));
        for (int i = 0; i < N_; ++i) {
            hx[i] = points[i].x;
            hy[i] = points[i].y;
        }

        cudaMalloc(&dPx_, static_cast<size_t>(N_) * sizeof(double));
        cudaMalloc(&dPy_, static_cast<size_t>(N_) * sizeof(double));
        cudaMemcpy(dPx_, hx.data(), static_cast<size_t>(N_) * sizeof(double), cudaMemcpyHostToDevice);
        cudaMemcpy(dPy_, hy.data(), static_cast<size_t>(N_) * sizeof(double), cudaMemcpyHostToDevice);

        cudaMalloc(&dClustered_, static_cast<size_t>(N_) * sizeof(unsigned char));
        cudaMalloc(&dUnclustered_, static_cast<size_t>(N_) * sizeof(int));

        workspaces_.resize(numStreams_);
        for (int t = 0; t < numStreams_; ++t) {
            Workspace& ws = workspaces_[t];
            cudaMalloc(&ws.dmax, static_cast<size_t>(batchSize_) * static_cast<size_t>(N_) * sizeof(double));
            cudaMalloc(&ws.members, static_cast<size_t>(batchSize_) * static_cast<size_t>(N_) * sizeof(int));
            cudaMalloc(&ws.cardinality, static_cast<size_t>(batchSize_) * sizeof(int));
            cudaMallocHost(&ws.hCardinality, static_cast<size_t>(batchSize_) * sizeof(int));
            cudaMallocHost(&ws.hMembers, static_cast<size_t>(N_) * sizeof(int));
            cudaStreamCreate(&ws.stream);
        }

        // Decide whether the full pairwise distance matrix fits comfortably.
        size_t freeMem = 0, totalMem = 0;
        cudaMemGetInfo(&freeMem, &totalMem);
        useMatrix_ = false;
        if (static_cast<size_t>(N_) <= 100000ULL) {
            const size_t needed = static_cast<size_t>(N_) * static_cast<size_t>(N_) * sizeof(double);
            const size_t margin = 256ULL * 1024ULL * 1024ULL;
            if (needed <= freeMem && (freeMem - needed) > margin) {
                if (cudaMalloc(&dDistanceMatrix_, needed) == cudaSuccess) {
                    const size_t total = static_cast<size_t>(N_) * static_cast<size_t>(N_);
                    const int blocks = static_cast<int>(std::min<size_t>((total + 255) / 256, 1u << 20));
                    cudaStream_t buildStream = workspaces_[0].stream;
                    buildDistanceMatrixKernel<<<blocks, 256, 0, buildStream>>>(dPx_, dPy_, N_, dDistanceMatrix_);
                    cudaStreamSynchronize(buildStream);
                    useMatrix_ = true;
                } else {
                    cudaGetLastError();
                }
            }
        }
    }

    ~QtSolver() {
        for (Workspace& ws : workspaces_) {
            if (ws.stream) cudaStreamDestroy(ws.stream);
            if (ws.dmax) cudaFree(ws.dmax);
            if (ws.members) cudaFree(ws.members);
            if (ws.cardinality) cudaFree(ws.cardinality);
            if (ws.hCardinality) cudaFreeHost(ws.hCardinality);
            if (ws.hMembers) cudaFreeHost(ws.hMembers);
        }
        if (dDistanceMatrix_) cudaFree(dDistanceMatrix_);
        if (dPx_) cudaFree(dPx_);
        if (dPy_) cudaFree(dPy_);
        if (dClustered_) cudaFree(dClustered_);
        if (dUnclustered_) cudaFree(dUnclustered_);
    }

    std::vector<Cluster> run() {
        std::vector<unsigned char> clustered(static_cast<size_t>(N_), 0);
        std::vector<int> unclustered(static_cast<size_t>(N_));
        std::iota(unclustered.begin(), unclustered.end(), 0);
        std::vector<Cluster> clusters;

        while (!unclustered.empty()) {
            CandidateResult localBest = evaluateSeeds(clustered, unclustered);

            uint64_t localKey = 0;
            if (localBest.cardinality > 0) {
                localKey = (static_cast<uint64_t>(static_cast<uint32_t>(localBest.cardinality)) << 32) |
                           static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(localBest.seed));
            }
            uint64_t globalKey = 632705;
            MPI_Allreduce(&localKey, &globalKey, 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);

            const int bestCardinality = static_cast<int>(globalKey >> 32);
            if (bestCardinality <= 0) {
                break;
            }
            const int bestSeed = static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(globalKey & 0xFFFFFFFFu));

            int ownerRank = 99;
            const int U = static_cast<int>(unclustered.size());
            for (int pos = 0; pos < U; ++pos) {
                if (unclustered[pos] == bestSeed) {
                    ownerRank = pos % world_;
                    break;
                }
            }

            localBest.members.resize(static_cast<size_t>(bestCardinality));
            MPI_Bcast(localBest.members.data(), bestCardinality, MPI_INT, ownerRank, MPI_COMM_WORLD);

            for (int m : localBest.members) {
                clustered[static_cast<size_t>(m)] = 1;
            }

            Cluster cluster;
            cluster.seed_point = bestSeed;
            cluster.members = std::move(localBest.members);
            clusters.push_back(std::move(cluster));

            unclustered.erase(
                std::remove_if(unclustered.begin(), unclustered.end(),
                               [&clustered](int idx) { return clustered[static_cast<size_t>(idx)] != 0; }),
                unclustered.end());
        }

        return clusters;
    }

  private:
    struct Workspace {
        double* dmax = nullptr;
        int* members = nullptr;
        int* cardinality = nullptr;
        int* hCardinality = nullptr;
        int* hMembers = nullptr;
        cudaStream_t stream = nullptr;
    };

    CandidateResult evaluateSeeds(const std::vector<unsigned char>& clustered,
                                  const std::vector<int>& unclustered) {
        CandidateResult result;
        const int U = static_cast<int>(unclustered.size());
        int localSeedCount = 0;
        if (rank_ < U) {
            localSeedCount = (U - rank_ + world_ - 1) / world_;
        }
        if (localSeedCount <= 0) {
            return result;
        }

        cudaStream_t copyStream = workspaces_[0].stream;
        cudaMemcpyAsync(dClustered_, clustered.data(),
                        static_cast<size_t>(N_) * sizeof(unsigned char),
                        cudaMemcpyHostToDevice, copyStream);
        cudaMemcpyAsync(dUnclustered_, unclustered.data(),
                        static_cast<size_t>(U) * sizeof(int),
                        cudaMemcpyHostToDevice, copyStream);
        cudaStreamSynchronize(copyStream);

        int activeThreads = std::min(numStreams_, std::max(1, localSeedCount));
        std::vector<CandidateResult> threadBest(static_cast<size_t>(activeThreads));

#pragma omp parallel num_threads(activeThreads)
        {
            const int t = omp_get_thread_num();
            cudaSetDevice(deviceId_);
            Workspace& ws = workspaces_[static_cast<size_t>(t)];

            const int start = static_cast<int>(static_cast<long long>(localSeedCount) * t / activeThreads);
            const int end = static_cast<int>(static_cast<long long>(localSeedCount) * (t + 1) / activeThreads);

            int threadBestCard = 0;
            int threadBestSeed = INT_MAX;
            std::vector<int> threadBestMembers;

            for (int bs = start; bs < end; bs += batchSize_) {
                const int bc = std::min(batchSize_, end - bs);
                if (useMatrix_) {
                    evaluateCandidateClustersKernel<true><<<bc, 256, 0, ws.stream>>>(
                        dDistanceMatrix_, dPx_, dPy_, dClustered_, dUnclustered_,
                        rank_, world_, bs, N_, threshold_,
                        ws.dmax, ws.members, ws.cardinality);
                } else {
                    evaluateCandidateClustersKernel<false><<<bc, 256, 0, ws.stream>>>(
                        nullptr, dPx_, dPy_, dClustered_, dUnclustered_,
                        rank_, world_, bs, N_, threshold_,
                        ws.dmax, ws.members, ws.cardinality);
                }

                cudaMemcpyAsync(ws.hCardinality, ws.cardinality,
                                static_cast<size_t>(bc) * sizeof(int),
                                cudaMemcpyDeviceToHost, ws.stream);
                cudaStreamSynchronize(ws.stream);

                int batchBestCard = 0;
                int batchBestBlock = -1;
                for (int k = 0; k < bc; ++k) {
                    const int card = ws.hCardinality[k];
                    if (card > batchBestCard) {
                        batchBestCard = card;
                        batchBestBlock = k;
                    }
                }

                if (batchBestCard > threadBestCard) {
                    threadBestCard = batchBestCard;
                    const int pos = rank_ + (bs + batchBestBlock) * world_;
                    threadBestSeed = unclustered[static_cast<size_t>(pos)];
                    cudaMemcpyAsync(ws.hMembers,
                                    ws.members + static_cast<size_t>(batchBestBlock) * static_cast<size_t>(N_),
                                    static_cast<size_t>(threadBestCard) * sizeof(int),
                                    cudaMemcpyDeviceToHost, ws.stream);
                    cudaStreamSynchronize(ws.stream);
                    threadBestMembers.assign(ws.hMembers, ws.hMembers + threadBestCard);
                }
            }

            CandidateResult& out = threadBest[static_cast<size_t>(t)];
            out.cardinality = threadBestCard;
            out.seed = threadBestSeed;
            out.members = std::move(threadBestMembers);
        }

        for (int t = 0; t < activeThreads; ++t) {
            CandidateResult& cand = threadBest[static_cast<size_t>(t)];
            if (cand.cardinality > result.cardinality) {
                result = std::move(cand);
            }
        }

        return result;
    }

    int N_;
    double threshold_;
    int rank_;
    int world_;
    int deviceId_ = 0;
    int numStreams_ = 1;
    int batchSize_ = 1;
    bool useMatrix_ = false;

    double* dPx_ = nullptr;
    double* dPy_ = nullptr;
    double* dDistanceMatrix_ = nullptr;
    unsigned char* dClustered_ = nullptr;
    int* dUnclustered_ = nullptr;
    std::vector<Workspace> workspaces_;
};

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
    MPI_Init(&argc, &argv);
    int rank = 0;
    int world = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world);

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
            if (rank == 0) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }
    
    if (num_points <= 0 || threshold <= 0.0) {
        if (rank == 0) {
            printf("Error: Invalid parameters (num_points=%d, threshold=%.2f)\n", 
                   num_points, threshold);
        }
        MPI_Finalize();
        return 1;
    }
    
    if (rank == 0) {
        printf("QT Clustering Benchmark\n");
        printf("Number of points: %d\n", num_points);
        printf("Distance threshold: %.2f\n", threshold);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }
    
    // Generate synthetic data (deterministic on every rank)
    std::vector<Point> points(static_cast<size_t>(num_points));
    generateSyntheticData(points, num_points);
    
    // Perform QT clustering
    auto cluster_start = std::chrono::high_resolution_clock::now();
    
    std::vector<Cluster> clusters;
    {
        QtSolver solver(points, threshold, rank, world);
        clusters = solver.run();
    }
    
    auto cluster_end = std::chrono::high_resolution_clock::now();
    const long local_cluster_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        cluster_end - cluster_start).count();
    long max_cluster_time = 0;
    MPI_Reduce(&local_cluster_time, &max_cluster_time, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    auto cluster_time = std::chrono::milliseconds(max_cluster_time);
    
    int exitCode = 0;
    if (rank == 0) {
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
            } else {
                printf("Validation: FAILED\n");
                exitCode = 1;
            }
        }
    }
    
    MPI_Finalize();
    return exitCode;
}
