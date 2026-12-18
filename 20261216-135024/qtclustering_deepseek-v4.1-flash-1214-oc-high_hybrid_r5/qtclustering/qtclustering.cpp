// QT Clustering Benchmark - Hybrid MPI + OpenMP + CUDA Version

#include <algorithm>
#include <chrono>
#include <climits>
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
    return std::sqrt(std::fma(dx, dx, dy * dy));
}

__device__ inline double deviceDistance(const double* px, const double* py, int a, int b) {
    double dx = __dsub_rn(px[a], px[b]);
    double dy = __dsub_rn(py[a], py[b]);
    double dy2 = __dmul_rn(dy, dy);
    double sum = __fma_rn(dx, dx, dy2);
    return __dsqrt_rn(sum);
}

__global__ void buildDistanceMatrixKernel(const double* __restrict__ px,
                                          const double* __restrict__ py,
                                          double* __restrict__ mat,
                                          int N) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (c >= N) return;
    mat[static_cast<size_t>(m) * N + c] = deviceDistance(px, py, m, c);
}

template <bool USE_MATRIX>
__global__ void candidateCardinalityKernel(const int* __restrict__ seeds,
                                           const unsigned char* __restrict__ clustered,
                                           const double* __restrict__ px,
                                           const double* __restrict__ py,
                                           const double* __restrict__ distMat,
                                           int N,
                                           double threshold,
                                           double* __restrict__ maxdistWorkspace,
                                           int* __restrict__ outCard) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const double INF = __longlong_as_double(0x7ff0000000000000LL);
    const int seed = seeds[bid];
    double* md = maxdistWorkspace + static_cast<size_t>(bid) * N;

    for (int c = tid; c < N; c += blockDim.x) {
        double v;
        if (clustered[c] || c == seed) {
            v = INF;
        } else if (USE_MATRIX) {
            const double d = __ldg(&distMat[static_cast<size_t>(seed) * N + c]);
            v = (d < threshold) ? d : INF;
        } else {
            const double d = deviceDistance(px, py, seed, c);
            v = (d < threshold) ? d : INF;
        }
        md[c] = v;
    }

    __shared__ double s_val[256];
    __shared__ int s_idx[256];
    int count = 1;

    while (true) {
        double bestVal = threshold;
        int bestIdx = -1;

        for (int c = tid; c < N; c += blockDim.x) {
            const double v = md[c];
            if (v < threshold) {
                if (bestIdx < 0 || v < bestVal || (v == bestVal && c < bestIdx)) {
                    bestVal = v;
                    bestIdx = c;
                }
            }
        }

        s_val[tid] = bestVal;
        s_idx[tid] = bestIdx;
        __syncthreads();

        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const int i2 = s_idx[tid + stride];
                const int i1 = s_idx[tid];
                const double v2 = s_val[tid + stride];
                const double v1 = s_val[tid];
                if (i2 >= 0 && (i1 < 0 || v2 < v1 || (v2 == v1 && i2 < i1))) {
                    s_val[tid] = v2;
                    s_idx[tid] = i2;
                }
            }
            __syncthreads();
        }

        const int chosen = s_idx[0];
        if (chosen < 0) break;

        count++;
        if (tid == 0) {
            md[chosen] = INF;
        }
        __syncthreads();

        if (USE_MATRIX) {
            const double* __restrict__ row = distMat + static_cast<size_t>(chosen) * N;
            for (int c = tid; c < N; c += blockDim.x) {
                const double cur = md[c];
                if (!(cur < threshold)) continue;
                const double d = __ldg(&row[c]);
                if (d > cur) {
                    md[c] = (d < threshold) ? d : INF;
                }
            }
        } else {
            for (int c = tid; c < N; c += blockDim.x) {
                const double cur = md[c];
                if (!(cur < threshold)) continue;
                const double d = deviceDistance(px, py, chosen, c);
                if (d > cur) {
                    md[c] = (d < threshold) ? d : INF;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        outCard[bid] = count;
    }
}

int generateCandidateClusterHost(const int seed_point,
                                 const std::vector<Point>& points,
                                 const std::vector<unsigned char>& clustered,
                                 const double threshold,
                                 const int N,
                                 std::vector<int>& members) {
    const double INF = std::numeric_limits<double>::infinity();
    std::vector<double> md(N);
    members.clear();
    members.push_back(seed_point);

    int nthreads = omp_get_max_threads();
    if (nthreads > 32) nthreads = 32;
    int work_threads = N / 128;
    if (work_threads < 1) work_threads = 1;
    if (nthreads > work_threads) nthreads = work_threads;

#pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int c = 0; c < N; ++c) {
        if (clustered[c] || c == seed_point) {
            md[c] = INF;
        } else {
            const double d = distance(points[c], points[seed_point]);
            md[c] = (d < threshold) ? d : INF;
        }
    }

    std::vector<double> bestVal(nthreads);
    std::vector<int> bestIdx(nthreads);
    int chosen = 0;

#pragma omp parallel num_threads(nthreads)
    {
        const int tid = omp_get_thread_num();
        const int nt = omp_get_num_threads();

        while (true) {
            double lv = threshold;
            int li = -1;
            for (int c = tid; c < N; c += nt) {
                const double v = md[c];
                if (v < threshold) {
                    if (li < 0 || v < lv || (v == lv && c < li)) {
                        lv = v;
                        li = c;
                    }
                }
            }
            bestVal[tid] = lv;
            bestIdx[tid] = li;
#pragma omp barrier
#pragma omp single
            {
                double bv = threshold;
                int bi = -1;
                for (int t = 0; t < nt; ++t) {
                    const int i = bestIdx[t];
                    if (i < 0) continue;
                    const double v = bestVal[t];
                    if (bi < 0 || v < bv || (v == bv && i < bi)) {
                        bv = v;
                        bi = i;
                    }
                }
                chosen = bi;
                if (chosen >= 0) {
                    members.push_back(chosen);
                    md[chosen] = INF;
                }
            }
            if (chosen < 0) break;
            const int ch = chosen;
            for (int c = tid; c < N; c += nt) {
                const double cur = md[c];
                if (!(cur < threshold)) continue;
                const double d = distance(points[c], points[ch]);
                if (d > cur) {
                    md[c] = (d < threshold) ? d : INF;
                }
            }
#pragma omp barrier
        }
    }

    return static_cast<int>(members.size());
}

struct LocalBest {
    int cardinality;
    int seed;
};

LocalBest findLocalBest(const std::vector<int>& seeds,
                        const std::vector<int>& cards) {
    const int count = static_cast<int>(seeds.size());
    int nthreads = omp_get_max_threads();
    if (nthreads > 32) nthreads = 32;
    if (nthreads > count) nthreads = count;
    if (nthreads < 1) nthreads = 1;

    std::vector<int> threadCard(nthreads, -1);
    std::vector<int> threadSeed(nthreads, INT_MAX);

#pragma omp parallel num_threads(nthreads)
    {
        const int tid = omp_get_thread_num();
        const int nt = omp_get_num_threads();
        int bestCard = -1;
        int bestSeed = INT_MAX;
        for (int i = tid; i < count; i += nt) {
            const int card = cards[i];
            const int seed = seeds[i];
            if (card > bestCard || (card == bestCard && seed < bestSeed)) {
                bestCard = card;
                bestSeed = seed;
            }
        }
        threadCard[tid] = bestCard;
        threadSeed[tid] = bestSeed;
    }

    LocalBest result{-1, INT_MAX};
    for (int t = 0; t < nthreads; ++t) {
        if (threadCard[t] > result.cardinality ||
            (threadCard[t] == result.cardinality && threadSeed[t] < result.seed)) {
            result.cardinality = threadCard[t];
            result.seed = threadSeed[t];
        }
    }
    return result;
}

static int g_cuda_device = 0;

void initializeCudaDevice() {
    int deviceCount = 0;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);
    if (err != cudaSuccess || deviceCount <= 0) {
        fprintf(stderr, "CUDA device unavailable: %s\n", cudaGetErrorString(err));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    MPI_Comm local_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local_comm);
    int local_rank = 0;
    MPI_Comm_rank(local_comm, &local_rank);
    MPI_Comm_free(&local_comm);

    g_cuda_device = local_rank % deviceCount;
    cudaSetDevice(g_cuda_device);
    if (cudaFree(nullptr) != cudaSuccess) {
        fprintf(stderr, "CUDA context initialization failed\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    cudaDeviceSynchronize();
}

std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  const double threshold,
                                  int world_rank,
                                  int world_size) {
    const int N = static_cast<int>(points.size());
    cudaSetDevice(g_cuda_device);

    std::vector<double> px(N), py(N);
    for (int i = 0; i < N; ++i) {
        px[i] = points[i].x;
        py[i] = points[i].y;
    }

    double* d_px = nullptr;
    double* d_py = nullptr;
    if (cudaMalloc(&d_px, static_cast<size_t>(N) * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&d_py, static_cast<size_t>(N) * sizeof(double)) != cudaSuccess) {
        fprintf(stderr, "CUDA allocation failed for coordinates\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    cudaMemcpy(d_px, px.data(), static_cast<size_t>(N) * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_py, py.data(), static_cast<size_t>(N) * sizeof(double), cudaMemcpyHostToDevice);

    double* d_distMat = nullptr;
    bool useMatrix = false;
    {
        size_t freeMem = 0, totalMem = 0;
        cudaMemGetInfo(&freeMem, &totalMem);
        const long long matrixBytes = static_cast<long long>(N) * N * sizeof(double);
        const long long limit = static_cast<long long>(freeMem / 3);
        const long long hardLimit = 4LL * 1024 * 1024 * 1024;
        if (matrixBytes > 0 && matrixBytes <= limit && matrixBytes <= hardLimit) {
            if (cudaMalloc(&d_distMat, static_cast<size_t>(matrixBytes)) == cudaSuccess) {
                useMatrix = true;
                const int block = 256;
                dim3 grid((N + block - 1) / block, N);
                buildDistanceMatrixKernel<<<grid, block>>>(d_px, d_py, d_distMat, N);
                cudaDeviceSynchronize();
            } else {
                d_distMat = nullptr;
            }
        }
    }

    long long batchCapLL = (128LL * 1024 * 1024) / (static_cast<long long>(N) * sizeof(double));
    if (batchCapLL < 1) batchCapLL = 1;
    if (batchCapLL > N) batchCapLL = N;
    const int batchCap = static_cast<int>(batchCapLL);

    double* d_maxdist = nullptr;
    int* d_card = nullptr;
    int* d_seeds = nullptr;
    unsigned char* d_clustered = nullptr;
    if (cudaMalloc(&d_maxdist, static_cast<size_t>(batchCap) * N * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&d_card, static_cast<size_t>(batchCap) * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&d_seeds, static_cast<size_t>(batchCap) * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&d_clustered, static_cast<size_t>(N) * sizeof(unsigned char)) != cudaSuccess) {
        fprintf(stderr, "CUDA allocation failed for workspaces\n");
        MPI_Abort(MPI_COMM_WORLD, 2);
    }

    std::vector<unsigned char> clustered(N, 0);
    std::vector<int> unclustered_indices(N);
    for (int i = 0; i < N; ++i) unclustered_indices[i] = i;

    std::vector<Cluster> clusters;
    std::vector<int> localSeeds;
    std::vector<int> localCards;

    while (!unclustered_indices.empty()) {
        localSeeds.clear();
        for (size_t idx = static_cast<size_t>(world_rank); idx < unclustered_indices.size();
             idx += static_cast<size_t>(world_size)) {
            localSeeds.push_back(unclustered_indices[idx]);
        }

        const int localCount = static_cast<int>(localSeeds.size());
        localCards.assign(localCount, 0);

        cudaMemcpy(d_clustered, clustered.data(), static_cast<size_t>(N) * sizeof(unsigned char),
                   cudaMemcpyHostToDevice);

        for (int offset = 0; offset < localCount; offset += batchCap) {
            const int bcount = std::min(batchCap, localCount - offset);
            cudaMemcpy(d_seeds, localSeeds.data() + offset, static_cast<size_t>(bcount) * sizeof(int),
                       cudaMemcpyHostToDevice);
            if (useMatrix) {
                candidateCardinalityKernel<true><<<bcount, 256>>>(
                    d_seeds, d_clustered, d_px, d_py, d_distMat, N, threshold,
                    d_maxdist, d_card);
            } else {
                candidateCardinalityKernel<false><<<bcount, 256>>>(
                    d_seeds, d_clustered, d_px, d_py, d_distMat, N, threshold,
                    d_maxdist, d_card);
            }
            cudaMemcpy(localCards.data() + offset,
                       d_card, static_cast<size_t>(bcount) * sizeof(int),
                       cudaMemcpyDeviceToHost);
        }

        const LocalBest localBest = findLocalBest(localSeeds, localCards);

        int globalMaxCardinality = -1;
        MPI_Allreduce(&localBest.cardinality, &globalMaxCardinality, 1, MPI_INT, MPI_MAX,
                      MPI_COMM_WORLD);
        const int candidateSeed =
            (localBest.cardinality == globalMaxCardinality) ? localBest.seed : INT_MAX;
        int bestSeed = -1;
        MPI_Allreduce(&candidateSeed, &bestSeed, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

        if (bestSeed < 0 || globalMaxCardinality <= 0) {
            break;
        }

        std::vector<int> bestMembers;
        generateCandidateClusterHost(bestSeed, points, clustered, threshold, N, bestMembers);

        if (world_rank == 0) {
            Cluster cluster;
            cluster.seed_point = bestSeed;
            cluster.members = bestMembers;
            clusters.push_back(cluster);
        }

        for (int member : bestMembers) {
            clustered[member] = 1;
        }

        unclustered_indices.erase(
            std::remove_if(unclustered_indices.begin(), unclustered_indices.end(),
                           [&clustered](int idx) { return clustered[idx] != 0; }),
            unclustered_indices.end());
    }

    cudaFree(d_clustered);
    cudaFree(d_seeds);
    cudaFree(d_card);
    cudaFree(d_maxdist);
    if (d_distMat) cudaFree(d_distMat);
    cudaFree(d_py);
    cudaFree(d_px);

    return clusters;
}

bool validateClusters(const std::vector<Cluster>& clusters,
                      const std::vector<Point>& points,
                      const double threshold) {
    bool valid = true;

    printf("Validating clusters:\n");

    const size_t num_clusters = clusters.size();
    std::vector<double> diameters(num_clusters, 0.0);
    std::vector<unsigned char> header_violation(num_clusters, 0);

#pragma omp parallel for schedule(dynamic)
    for (size_t c = 0; c < num_clusters; ++c) {
        const auto& cluster = clusters[c];
        double max_diameter = 0.0;
        for (size_t i = 0; i < cluster.members.size(); ++i) {
            for (size_t j = i + 1; j < cluster.members.size(); ++j) {
                const double dist = distance(points[cluster.members[i]],
                                             points[cluster.members[j]]);
                max_diameter = std::max(max_diameter, dist);
            }
        }
        diameters[c] = max_diameter;
        if (max_diameter > threshold * 1.001) {
            header_violation[c] = 1;
        }
    }

    for (size_t c = 0; c < num_clusters; ++c) {
        const auto& cluster = clusters[c];
        const double max_diameter = diameters[c];
        if (c < 10) {
            printf("  Cluster %zu: size=%zu, seed=%d, diameter=%.4f\n",
                   c, cluster.members.size(), cluster.seed_point, max_diameter);
        }
        if (header_violation[c]) {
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
    int world_rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    int num_points = 1000;
    double threshold = 2.0;
    int validate_flag = 0;
    int print_flag = 0;
    int status = 0;

    if (world_rank == 0) {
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
                status = 100;
                break;
            } else {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
                status = 101;
                break;
            }
        }

        if (status == 0 && (num_points <= 0 || threshold <= 0.0)) {
            printf("Error: Invalid parameters (num_points=%d, threshold=%.2f)\n",
                   num_points, threshold);
            status = 101;
        }
        validate_flag = validate ? 1 : 0;
        print_flag = printResults ? 1 : 0;
    }

    MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&num_points, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&threshold, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&validate_flag, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&print_flag, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (status != 0) {
        MPI_Finalize();
        return (status == 100) ? 0 : 1;
    }

    const bool validate = (validate_flag != 0);
    const bool printResults = (print_flag != 0);

    if (world_rank == 0) {
        printf("QT Clustering Benchmark\n");
        printf("Number of points: %d\n", num_points);
        printf("Distance threshold: %.2f\n", threshold);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    std::vector<Point> points(num_points);
    if (world_rank == 0) {
        generateSyntheticData(points, num_points);
    }
    {
        std::vector<double> coords(static_cast<size_t>(num_points) * 2);
        if (world_rank == 0) {
            for (int i = 0; i < num_points; ++i) {
                coords[2 * i] = points[i].x;
                coords[2 * i + 1] = points[i].y;
            }
        }
        MPI_Bcast(coords.data(), num_points * 2, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (world_rank != 0) {
            for (int i = 0; i < num_points; ++i) {
                points[i] = {coords[2 * i], coords[2 * i + 1]};
            }
        }
    }

    initializeCudaDevice();
    MPI_Barrier(MPI_COMM_WORLD);
    auto cluster_start = std::chrono::high_resolution_clock::now();

    const std::vector<Cluster> clusters = qtClustering(points, threshold, world_rank, world_size);

    MPI_Barrier(MPI_COMM_WORLD);
    auto cluster_end = std::chrono::high_resolution_clock::now();
    auto cluster_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        cluster_end - cluster_start);
    long local_cluster_time = cluster_time.count();
    long max_cluster_time = 0;
    MPI_Reduce(&local_cluster_time, &max_cluster_time, 1, MPI_LONG, MPI_MAX,
               0, MPI_COMM_WORLD);
    cluster_time = std::chrono::milliseconds(max_cluster_time);

    if (world_rank == 0) {
        printf("Clustering time: %ld ms\n", cluster_time.count());
        printf("Clusters found: %zu\n", clusters.size());

        int total_clustered = 0;
        int max_cluster_size = 0;

#pragma omp parallel for reduction(+:total_clustered) reduction(max:max_cluster_size)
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

        if (validate) {
            const bool valid = validateClusters(clusters, points, threshold);

            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
            }
            MPI_Finalize();
            return valid ? 0 : 1;
        }
    }

    MPI_Finalize();
    return 0;
}
