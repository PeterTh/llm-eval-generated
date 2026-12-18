// QT Clustering Benchmark - Hybrid MPI + OpenMP + CUDA Version
//
// QT (Quality Threshold) clustering is an algorithm that builds clusters
// by starting with a seed point and iteratively adding the closest point
// that maintains the cluster's diameter below a threshold.
//
// Parallelization strategy:
//   * MPI    : distributes candidate seeds across cluster nodes / GPUs.
//   * OpenMP : drives concurrent CUDA streams / thread teams per rank and
//              parallelizes host-side reduction and validation.
//   * CUDA   : computes pairwise distances and evaluates candidate clusters
//              with one cooperative thread block per candidate seed.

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

static constexpr int CUDA_BLOCK_SIZE = 256;
static constexpr double CUDA_INF = 1.7976931348623157e308;

__global__ void computeDistanceMatrixKernel(const double* __restrict__ xs,
                                            const double* __restrict__ ys,
                                            double* __restrict__ dist,
                                            int N) {
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(N);
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int i = static_cast<int>(idx / static_cast<size_t>(N));
        const int j = static_cast<int>(idx % static_cast<size_t>(N));
        const double dx = xs[i] - xs[j];
        const double dy = ys[i] - ys[j];
        dist[idx] = sqrt(dx * dx + dy * dy);
    }
}

// One thread block cooperatively generates the candidate cluster for a seed.
// The kernel is persistent: each block loops over seeds with a grid stride.
template <bool USE_MATRIX>
__global__ void evaluateSeedsKernel(const double* __restrict__ xs,
                                    const double* __restrict__ ys,
                                    const double* __restrict__ dist_matrix,
                                    const unsigned char* __restrict__ clustered,
                                    int N,
                                    double threshold,
                                    const int* __restrict__ seeds,
                                    int num_seeds,
                                    int* __restrict__ out_cards,
                                    unsigned char* __restrict__ ws_flags,
                                    int* __restrict__ ws_members,
                                    int* __restrict__ out_members) {
    __shared__ double s_dist[CUDA_BLOCK_SIZE];
    __shared__ int s_idx[CUDA_BLOCK_SIZE];

    const int tid = threadIdx.x;
    const int nwords = (N + 7) >> 3;
    unsigned char* flags = ws_flags + static_cast<size_t>(blockIdx.x) * nwords;
    int* members = ws_members + static_cast<size_t>(blockIdx.x) * N;

    for (int s = blockIdx.x; s < num_seeds; s += gridDim.x) {
        const int seed = seeds[s];

        for (int i = tid; i < nwords; i += blockDim.x) {
            flags[i] = 0;
        }
        __syncthreads();

        if (tid == 0) {
            flags[seed >> 3] |= static_cast<unsigned char>(1u << (seed & 7));
            members[0] = seed;
        }
        int msize = 1;
        __syncthreads();

        while (msize < N) {
            double my_best_dist = CUDA_INF;
            int my_best_idx = 0x7fffffff;

            for (int cand = tid; cand < N; cand += blockDim.x) {
                if (clustered[cand]) continue;
                if (flags[cand >> 3] & (1u << (cand & 7))) continue;

                const double px = xs[cand];
                const double py = ys[cand];
                double max_dist = 0.0;
                if (USE_MATRIX) {
                    for (int k = 0; k < msize; ++k) {
                        const int m = members[k];
                        const double d = dist_matrix[static_cast<size_t>(m) * N + cand];
                        if (d > max_dist) max_dist = d;
                    }
                } else {
                    for (int k = 0; k < msize; ++k) {
                        const int m = members[k];
                        const double dx = px - xs[m];
                        const double dy = py - ys[m];
                        const double d = sqrt(dx * dx + dy * dy);
                        if (d > max_dist) max_dist = d;
                    }
                }

                if (max_dist < threshold) {
                    if (max_dist < my_best_dist ||
                        (max_dist == my_best_dist && cand < my_best_idx)) {
                        my_best_dist = max_dist;
                        my_best_idx = cand;
                    }
                }
            }

            s_dist[tid] = my_best_dist;
            s_idx[tid] = my_best_idx;
            __syncthreads();

            for (int offset = CUDA_BLOCK_SIZE >> 1; offset > 0; offset >>= 1) {
                if (tid < offset) {
                    const double d2 = s_dist[tid + offset];
                    const int i2 = s_idx[tid + offset];
                    const double d1 = s_dist[tid];
                    const int i1 = s_idx[tid];
                    if (d2 < d1 || (d2 == d1 && i2 < i1)) {
                        s_dist[tid] = d2;
                        s_idx[tid] = i2;
                    }
                }
                __syncthreads();
            }

            const int best_idx = s_idx[0];
            if (best_idx == 0x7fffffff) {
                break;
            }

            if (tid == 0) {
                flags[best_idx >> 3] |= static_cast<unsigned char>(1u << (best_idx & 7));
                members[msize] = best_idx;
            }
            ++msize;
            __syncthreads();
        }

        if (tid == 0) {
            out_cards[s] = msize;
        }
        if (out_members != nullptr && s == 0) {
            for (int i = tid; i < msize; i += blockDim.x) {
                out_members[i] = members[i];
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Hybrid QT clustering
// ---------------------------------------------------------------------------

struct QtWorkspace {
    int N = 0;
    int device = 0;
    int max_threads = 1;
    int max_blocks = 64;

    double* d_x = nullptr;
    double* d_y = nullptr;
    double* d_dist = nullptr;
    unsigned char* d_clustered = nullptr;
    int* d_unclustered = nullptr;
    int* d_cards = nullptr;
    int* d_extract_seed = nullptr;
    int* d_best_members = nullptr;
    unsigned char* d_ws_flags = nullptr;
    int* d_ws_members = nullptr;

    std::vector<cudaStream_t> streams;
    bool use_matrix = false;
};

static void checkCuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

static void allocateWorkspace(QtWorkspace& ws,
                              const std::vector<Point>& points,
                              int device_id,
                              int max_threads,
                              const std::vector<unsigned char>& clustered_init) {
    const int N = static_cast<int>(points.size());
    ws.N = N;
    ws.device = device_id;
    ws.max_threads = max_threads;
    ws.max_blocks = 64;

    ws.use_matrix = (N <= 12000);

    std::vector<double> hx(N), hy(N);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        hx[i] = points[i].x;
        hy[i] = points[i].y;
    }

    checkCuda(cudaMalloc(&ws.d_x, sizeof(double) * N), "cudaMalloc d_x");
    checkCuda(cudaMalloc(&ws.d_y, sizeof(double) * N), "cudaMalloc d_y");
    checkCuda(cudaMemcpy(ws.d_x, hx.data(), sizeof(double) * N, cudaMemcpyHostToDevice), "copy d_x");
    checkCuda(cudaMemcpy(ws.d_y, hy.data(), sizeof(double) * N, cudaMemcpyHostToDevice), "copy d_y");

    if (ws.use_matrix) {
        const size_t total = static_cast<size_t>(N) * static_cast<size_t>(N);
        checkCuda(cudaMalloc(&ws.d_dist, sizeof(double) * total), "cudaMalloc d_dist");
        int blocks = static_cast<int>((total + CUDA_BLOCK_SIZE - 1) / CUDA_BLOCK_SIZE);
        if (blocks > 65535) blocks = 65535;
        computeDistanceMatrixKernel<<<blocks, CUDA_BLOCK_SIZE>>>(
            ws.d_x, ws.d_y, ws.d_dist, N);
        checkCuda(cudaGetLastError(), "computeDistanceMatrixKernel");
    }

    checkCuda(cudaMalloc(&ws.d_clustered, sizeof(unsigned char) * N), "cudaMalloc d_clustered");
    checkCuda(cudaMemcpy(ws.d_clustered, clustered_init.data(),
                         sizeof(unsigned char) * N, cudaMemcpyHostToDevice),
              "copy d_clustered");
    checkCuda(cudaMalloc(&ws.d_unclustered, sizeof(int) * N), "cudaMalloc d_unclustered");
    checkCuda(cudaMalloc(&ws.d_cards, sizeof(int) * N), "cudaMalloc d_cards");
    checkCuda(cudaMalloc(&ws.d_extract_seed, sizeof(int)), "cudaMalloc d_extract_seed");
    checkCuda(cudaMalloc(&ws.d_best_members, sizeof(int) * N), "cudaMalloc d_best_members");

    const size_t nwords = static_cast<size_t>((N + 7) >> 3);
    const size_t flag_bytes = static_cast<size_t>(ws.max_threads) * ws.max_blocks * nwords;
    const size_t member_count = static_cast<size_t>(ws.max_threads) * ws.max_blocks * N;
    checkCuda(cudaMalloc(&ws.d_ws_flags, flag_bytes), "cudaMalloc d_ws_flags");
    checkCuda(cudaMalloc(&ws.d_ws_members, sizeof(int) * member_count), "cudaMalloc d_ws_members");

    ws.streams.resize(static_cast<size_t>(max_threads));
    for (int t = 0; t < max_threads; ++t) {
        checkCuda(cudaStreamCreate(&ws.streams[static_cast<size_t>(t)]), "cudaStreamCreate");
    }
}

static void freeWorkspace(QtWorkspace& ws) {
    for (cudaStream_t st : ws.streams) {
        cudaStreamDestroy(st);
    }
    ws.streams.clear();
    cudaFree(ws.d_x);
    cudaFree(ws.d_y);
    cudaFree(ws.d_dist);
    cudaFree(ws.d_clustered);
    cudaFree(ws.d_unclustered);
    cudaFree(ws.d_cards);
    cudaFree(ws.d_extract_seed);
    cudaFree(ws.d_best_members);
    cudaFree(ws.d_ws_flags);
    cudaFree(ws.d_ws_members);
}

static uint64_t encodeKey(int card, int seed) {
    return (static_cast<uint64_t>(card + 1) << 32) |
           static_cast<uint64_t>(~static_cast<uint32_t>(seed));
}

static void decodeKey(uint64_t key, int& card, int& seed) {
    card = static_cast<int>(key >> 32) - 1;
    seed = static_cast<int>(~static_cast<uint32_t>(key & 0xffffffffu));
}

// Main QT clustering algorithm (hybrid MPI + OpenMP + CUDA)
std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  const double threshold,
                                  MPI_Comm comm,
                                  QtWorkspace& ws,
                                  const int device_id) {
    const int N = static_cast<int>(points.size());
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    std::vector<unsigned char> clustered(N, 0);
    std::vector<unsigned char> clustered_init(N, 0);
    std::vector<int> unclustered_indices;
    unclustered_indices.reserve(N);
    std::vector<Cluster> clusters;

    for (int i = 0; i < N; ++i) {
        unclustered_indices.push_back(i);
    }

    const int max_threads = ws.max_threads;
    const size_t nwords = static_cast<size_t>((N + 7) >> 3);
    const size_t flags_per_thread = static_cast<size_t>(ws.max_blocks) * nwords;
    const size_t members_per_thread = static_cast<size_t>(ws.max_blocks) * N;

    std::vector<int> host_cards(N, 0);
    std::vector<uint64_t> thread_keys(static_cast<size_t>(max_threads), 0);
    std::vector<int> best_members;
    std::vector<int> extract_host_members(N, 0);

    // Initial device state
    checkCuda(cudaMemcpy(ws.d_clustered, clustered_init.data(),
                         sizeof(unsigned char) * N, cudaMemcpyHostToDevice),
              "copy initial clustered");

    while (!unclustered_indices.empty()) {
        const int n_unclustered = static_cast<int>(unclustered_indices.size());
        const int start = static_cast<int>((static_cast<long long>(rank) * n_unclustered) / size);
        const int end = static_cast<int>((static_cast<long long>(rank + 1) * n_unclustered) / size);

        // Upload current unclustered seed list to the GPU
        checkCuda(cudaMemcpy(ws.d_unclustered, unclustered_indices.data(),
                             sizeof(int) * n_unclustered, cudaMemcpyHostToDevice),
                  "copy unclustered");
        checkCuda(cudaMemcpy(ws.d_clustered, clustered.data(),
                             sizeof(unsigned char) * N, cudaMemcpyHostToDevice),
                  "copy clustered");

        // OpenMP thread team drives concurrent CUDA streams over seed slices.
        #pragma omp parallel num_threads(max_threads)
        {
            const int tid = omp_get_thread_num();
            const int nth = omp_get_num_threads();
            checkCuda(cudaSetDevice(device_id), "cudaSetDevice");

            const int tstart = start + static_cast<int>(
                (static_cast<long long>(tid) * (end - start)) / nth);
            const int tend = start + static_cast<int>(
                (static_cast<long long>(tid + 1) * (end - start)) / nth);
            const int tcount = tend - tstart;

            uint64_t local_key = 0;
            if (tcount > 0) {
                const int blocks = std::min(tcount, ws.max_blocks);
                unsigned char* flags = ws.d_ws_flags + static_cast<size_t>(tid) * flags_per_thread;
                int* members = ws.d_ws_members + static_cast<size_t>(tid) * members_per_thread;
                cudaStream_t stream = ws.streams[static_cast<size_t>(tid)];

                if (ws.use_matrix) {
                    evaluateSeedsKernel<true><<<blocks, CUDA_BLOCK_SIZE, 0, stream>>>(
                        ws.d_x, ws.d_y, ws.d_dist, ws.d_clustered, N, threshold,
                        ws.d_unclustered + tstart, tcount, ws.d_cards + tstart,
                        flags, members, nullptr);
                } else {
                    evaluateSeedsKernel<false><<<blocks, CUDA_BLOCK_SIZE, 0, stream>>>(
                        ws.d_x, ws.d_y, nullptr, ws.d_clustered, N, threshold,
                        ws.d_unclustered + tstart, tcount, ws.d_cards + tstart,
                        flags, members, nullptr);
                }
                checkCuda(cudaGetLastError(), "evaluateSeedsKernel");
                checkCuda(cudaMemcpyAsync(host_cards.data() + tstart, ws.d_cards + tstart,
                                          sizeof(int) * tcount, cudaMemcpyDeviceToHost, stream),
                          "copy cards async");
                checkCuda(cudaStreamSynchronize(stream), "stream sync");

                for (int i = tstart; i < tend; ++i) {
                    const int card = host_cards[i];
                    const int seed = unclustered_indices[i];
                    const uint64_t key = encodeKey(card, seed);
                    if (key > local_key) local_key = key;
                }
            }
            thread_keys[static_cast<size_t>(tid)] = local_key;
        }

        uint64_t local_best = 0;
        for (int t = 0; t < max_threads; ++t) {
            local_best = std::max(local_best, thread_keys[static_cast<size_t>(t)]);
        }

        uint64_t global_best = 0;
        MPI_Allreduce(&local_best, &global_best, 1, MPI_UINT64_T, MPI_MAX, comm);

        if (global_best == 0) {
            break;
        }

        int best_card = 0;
        int best_seed = -1;
        decodeKey(global_best, best_card, best_seed);
        if (best_seed < 0 || best_card <= 0) {
            break;
        }

        // Locate owning rank for the winning seed
        const int pos = static_cast<int>(
            std::lower_bound(unclustered_indices.begin(), unclustered_indices.end(), best_seed)
            - unclustered_indices.begin());
        int owner = 0;
        for (int r = 0; r < size; ++r) {
            const int rs = static_cast<int>((static_cast<long long>(r) * n_unclustered) / size);
            const int re = static_cast<int>((static_cast<long long>(r + 1) * n_unclustered) / size);
            if (pos >= rs && pos < re) {
                owner = r;
                break;
            }
        }

        int count = 0;
        if (rank == owner) {
            checkCuda(cudaMemcpy(ws.d_extract_seed, &best_seed, sizeof(int),
                                 cudaMemcpyHostToDevice), "copy extract seed");
            if (ws.use_matrix) {
                evaluateSeedsKernel<true><<<1, CUDA_BLOCK_SIZE>>>(
                    ws.d_x, ws.d_y, ws.d_dist, ws.d_clustered, N, threshold,
                    ws.d_extract_seed, 1, ws.d_cards,
                    ws.d_ws_flags, ws.d_ws_members, ws.d_best_members);
            } else {
                evaluateSeedsKernel<false><<<1, CUDA_BLOCK_SIZE>>>(
                    ws.d_x, ws.d_y, nullptr, ws.d_clustered, N, threshold,
                    ws.d_extract_seed, 1, ws.d_cards,
                    ws.d_ws_flags, ws.d_ws_members, ws.d_best_members);
            }
            checkCuda(cudaGetLastError(), "extract kernel");
            checkCuda(cudaDeviceSynchronize(), "extract sync");
            checkCuda(cudaMemcpy(&count, ws.d_cards, sizeof(int), cudaMemcpyDeviceToHost),
                      "copy count");
            if (count > 0) {
                checkCuda(cudaMemcpy(extract_host_members.data(), ws.d_best_members,
                                     sizeof(int) * count, cudaMemcpyDeviceToHost),
                          "copy members");
            }
        }

        MPI_Bcast(&count, 1, MPI_INT, owner, comm);
        if (count <= 0) {
            break;
        }
        best_members.resize(static_cast<size_t>(count));
        if (rank == owner) {
            std::copy(extract_host_members.begin(), extract_host_members.begin() + count,
                      best_members.begin());
        }
        MPI_Bcast(best_members.data(), count, MPI_INT, owner, comm);

        if (rank == 0) {
            Cluster cluster;
            cluster.seed_point = best_seed;
            cluster.members = best_members;
            clusters.push_back(std::move(cluster));
        }

        for (int i = 0; i < count; ++i) {
            clustered[best_members[static_cast<size_t>(i)]] = 1;
        }

        unclustered_indices.erase(
            std::remove_if(unclustered_indices.begin(), unclustered_indices.end(),
                           [&clustered](int idx) { return clustered[idx] != 0; }),
            unclustered_indices.end());
    }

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
        const int msize = static_cast<int>(cluster.members.size());

        // Check diameter (max distance between any two points)
        #pragma omp parallel for schedule(dynamic) reduction(max:max_diameter)
        for (int i = 0; i < msize; ++i) {
            const Point& pi = points[cluster.members[static_cast<size_t>(i)]];
            for (int j = i + 1; j < msize; ++j) {
                const double dist = distance(pi, points[cluster.members[static_cast<size_t>(j)]]);
                if (dist > max_diameter) max_diameter = dist;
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
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Determine local rank / node size to assign GPUs
    MPI_Comm local_comm = MPI_COMM_WORLD;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local_comm);
    int local_rank = 0;
    int local_size = 1;
    MPI_Comm_rank(local_comm, &local_rank);
    MPI_Comm_size(local_comm, &local_size);
    MPI_Comm_free(&local_comm);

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

    // Generate synthetic data on rank 0 and distribute
    std::vector<Point> points(static_cast<size_t>(num_points));
    if (rank == 0) {
        generateSyntheticData(points, num_points);
    }
    MPI_Bcast(points.data(), static_cast<int>(sizeof(Point) * points.size()),
              MPI_BYTE, 0, MPI_COMM_WORLD);

    // Select GPU for this rank
    int device_count = 0;
    checkCuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    if (device_count <= 0) {
        fprintf(stderr, "No CUDA device available on rank %d\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const int device_id = local_rank % device_count;
    checkCuda(cudaSetDevice(device_id), "cudaSetDevice main");

    int max_threads = omp_get_max_threads();
    if (max_threads > 8) max_threads = 8;
    if (max_threads < 1) max_threads = 1;

    QtWorkspace ws;
    std::vector<unsigned char> clustered_init(static_cast<size_t>(num_points), 0);
    auto cluster_start = std::chrono::high_resolution_clock::now();
    allocateWorkspace(ws, points, device_id, max_threads, clustered_init);

    // Perform QT clustering

    const std::vector<Cluster> clusters = qtClustering(points, threshold,
                                                       MPI_COMM_WORLD, ws, device_id);

    checkCuda(cudaDeviceSynchronize(), "clustering timing sync");
    auto cluster_end = std::chrono::high_resolution_clock::now();
    long local_cluster_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        cluster_end - cluster_start).count();
    long max_cluster_time = 0;
    MPI_Reduce(&local_cluster_time, &max_cluster_time, 1, MPI_LONG, MPI_MAX,
               0, MPI_COMM_WORLD);
    auto cluster_time = std::chrono::milliseconds(max_cluster_time);

    if (rank == 0) {
        printf("Clustering time: %ld ms\n", cluster_time.count());
        printf("Clusters found: %zu\n", clusters.size());

        // Calculate statistics and performance metrics
        int total_clustered = 0;
        int max_cluster_size = 0;

        for (size_t i = 0; i < clusters.size(); ++i) {
            const int csize = static_cast<int>(clusters[i].members.size());
            total_clustered += csize;
            max_cluster_size = std::max(max_cluster_size, csize);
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
        const double clusters_per_sec = time_sec > 0.0 ? clusters.size() / time_sec : 0.0;
        const double points_per_sec = time_sec > 0.0 ? num_points / time_sec : 0.0;
        printf("Performance: %.1f clusters/s, %.1f points/s\n",
               clusters_per_sec, points_per_sec);
    }

    // Print results for external validation
    if (printResults) {
        if (rank == 0) {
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

    int return_code = 0;
    if (validate) {
        if (rank == 0) {
            const bool valid = validateClusters(clusters, points, threshold);
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
                return_code = 1;
            }
        }
    }

    freeWorkspace(ws);
    MPI_Finalize();
    return return_code;
}
