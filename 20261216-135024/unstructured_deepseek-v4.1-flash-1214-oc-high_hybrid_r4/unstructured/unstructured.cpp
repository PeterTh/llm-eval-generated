#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include <mpi.h>
#include <cuda_runtime.h>
#include <omp.h>

#include "../common/results_output.hpp"

// Types to represent unstructured mesh elements
using idx_t = uint64_t;
using val_t = double;

// Maximum number of connections per element (for a 2D grid: 4 neighbors)
constexpr int MAX_CONNECTIONS = 8;

// Material properties for energy transfer
struct Material {
    val_t transfer_coeff;  // Energy transfer coefficient
    val_t external_flow;   // External energy source/sink
};

// Static connectivity information for each element
struct ElementStatic {
    idx_t material_idx;
    idx_t num_connections;
    idx_t connected_idx[MAX_CONNECTIONS];     // Indices of connected elements
    val_t connected_flux[MAX_CONNECTIONS];    // Flux coefficients for each connection
};

// Dynamic state for each element
struct ElementDynamic {
    val_t current_energy;
    val_t total_flux;
};

// World state
struct World {
    std::vector<Material> materials;
    std::vector<ElementStatic> elements_static;
    std::vector<ElementDynamic> elements_dynamic;
    std::vector<ElementDynamic> elements_dynamic_swap;
};

// Material type IDs
constexpr idx_t DEFAULT_MAT_ID = 0;
constexpr idx_t INFLOW_MAT_ID = 1;
constexpr idx_t OUTFLOW_MAT_ID = 2;

// CUDA kernel: each thread advances one locally owned element.
__global__ void simulateKernel(const int* __restrict__ mat_idx,
                               const int* __restrict__ num_conn,
                               const int* __restrict__ conn_idx,
                               const double* __restrict__ conn_flux,
                               const double* __restrict__ cur_energy,
                               const double* __restrict__ cur_flux,
                               double* __restrict__ next_energy,
                               double* __restrict__ next_flux,
                               const Material* __restrict__ materials,
                               int n_local,
                               int n_cols) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_local) return;

    // Owned elements live in padded rows 1..n_rows, offset by one row.
    const int p = i + n_cols;
    const Material mat = materials[mat_idx[i]];
    const double my_energy = cur_energy[p];

    double total_flux = mat.external_flow;
    const int nc = num_conn[i];
    for (int j = 0; j < nc; ++j) {
        const int nb = conn_idx[j * n_local + i];
        total_flux += (cur_energy[nb] - my_energy) *
                      mat.transfer_coeff * conn_flux[j * n_local + i] * 0.25;
    }

    next_energy[p] = cur_energy[p] + total_flux;
    next_flux[p] = cur_flux[p] + fabs(total_flux);
}

static inline int ownedStartRow(int rank, int n_root, int size) {
    const int base = n_root / size;
    const int rem = n_root % size;
    return rank * base + std::min(rank, rem);
}

static inline int ownedNumRows(int rank, int n_root, int size) {
    const int base = n_root / size;
    const int rem = n_root % size;
    return base + (rank < rem ? 1 : 0);
}

static inline int ownerOfRow(int x, int n_root, int size) {
    const int base = n_root / size;
    const int rem = n_root % size;
    const int threshold = rem * (base + 1);
    if (x < threshold) {
        return x / (base + 1);
    }
    if (base == 0) return rem;
    return rem + (x - threshold) / base;
}

// Build the local slab mesh (row-partitioned) in parallel on the host.
static void buildLocalMesh(int rank, int size, int n_root,
                           std::vector<int>& mat_idx,
                           std::vector<int>& num_conn,
                           std::vector<int>& conn_idx,
                           std::vector<double>& conn_flux) {
    const int x_start = ownedStartRow(rank, n_root, size);
    const int n_rows = ownedNumRows(rank, n_root, size);
    const int n = n_root;
    const size_t local_elems = static_cast<size_t>(n_rows) * n;

    mat_idx.assign(local_elems, 0);
    num_conn.assign(local_elems, 0);
    conn_idx.assign(local_elems * MAX_CONNECTIONS, 0);
    conn_flux.assign(local_elems * MAX_CONNECTIONS, 0.0);

    const int offsets[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

    #pragma omp parallel for schedule(static)
    for (size_t li = 0; li < local_elems; ++li) {
        const int r = static_cast<int>(li / n);
        const int y = static_cast<int>(li % n);
        const int x = x_start + r;

        idx_t midx = DEFAULT_MAT_ID;
        if (x == 0 && y == 0) midx = INFLOW_MAT_ID;
        else if (x == 0 && y == n - 1) midx = OUTFLOW_MAT_ID;
        else if (x == n - 1 && y == 0) midx = OUTFLOW_MAT_ID;
        else if (x == n - 1 && y == n - 1) midx = INFLOW_MAT_ID;
        mat_idx[li] = static_cast<int>(midx);

        int nc = 0;
        for (int k = 0; k < 4; ++k) {
            const int nx = x + offsets[k][0];
            const int ny = y + offsets[k][1];
            if (nx >= 0 && nx < n && ny >= 0 && ny < n) {
                // Padded local index: row 0 is the upper halo, row 1 is x_start.
                const int p_nb = (nx - x_start + 1) * n + ny;
                conn_idx[static_cast<size_t>(nc) * local_elems + li] = p_nb;
                conn_flux[static_cast<size_t>(nc) * local_elems + li] = 1.0;
                ++nc;
            }
        }
        num_conn[li] = nc;
    }
}

// Validate simulation results using gathered global vectors.
static bool validateResultsVectors(const std::vector<double>& energy,
                                   const std::vector<double>& flux) {
    val_t energy_sum = 0.0;
    val_t flux_sum = 0.0;
    val_t energy_max = std::numeric_limits<val_t>::lowest();
    val_t energy_min = std::numeric_limits<val_t>::max();

    for (size_t i = 0; i < energy.size(); ++i) {
        energy_sum += energy[i];
        flux_sum += flux[i];
        energy_max = std::max(energy[i], energy_max);
        energy_min = std::min(energy[i], energy_min);
    }

    printf("Validation results:\n");
    printf("  Energy sum: %.12f\n", energy_sum);
    printf("  Flux sum: %.2f\n", flux_sum);
    printf("  Energy range: [%.6f, %.6f]\n", energy_min, energy_max);

    constexpr val_t energy_epsilon = 1e-8;

    if (!std::isfinite(energy_sum)) {
        printf("  ERROR: Energy sum is not finite\n");
        return false;
    }

    if (std::abs(energy_sum) > energy_epsilon) {
        printf("  WARNING: Energy sum diverged from 0 (expected conservation)\n");
    }

    if (!std::isfinite(flux_sum)) {
        printf("  ERROR: Flux sum is not finite\n");
        return false;
    }

    if (!std::isfinite(energy_max) || !std::isfinite(energy_min)) {
        printf("  ERROR: Energy extrema are not finite\n");
        return false;
    }

    printf("  Validation: PASSED\n");
    return true;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Grid size (NxN elements) (default: 512)\n");
    printf("  -i <num>     Number of simulation iterations (default: 10)\n");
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

    int n_elems_root = 512;
    int n_iters = 10;
    bool validate = false;
    bool printResults = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n_elems_root = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) {
            n_iters = atoi(argv[++i]);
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

    const int n_elems = n_elems_root * n_elems_root;
    const int n_rows = ownedNumRows(rank, n_elems_root, size);
    const int x_start = ownedStartRow(rank, n_elems_root, size);
    const int x_end = x_start + n_rows;
    const size_t local_elems = static_cast<size_t>(n_rows) * n_elems_root;
    const size_t padded_elems = static_cast<size_t>(n_rows + 2) * n_elems_root;

    // MPI neighbors for halo exchange.
    int neighbor_up = (x_start > 0) ? ownerOfRow(x_start - 1, n_elems_root, size) : MPI_PROC_NULL;
    int neighbor_down = (x_end < n_elems_root) ? ownerOfRow(x_end, n_elems_root, size) : MPI_PROC_NULL;

    if (rank == 0) {
        printf("Unstructured Mesh Energy Transfer Benchmark\n");
        printf("============================================\n");
        printf("Grid size: %d x %d = %d elements\n", n_elems_root, n_elems_root, n_elems);
        printf("Iterations: %d\n", n_iters);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("\n");
        printf("Building unstructured mesh...\n");
    }

    // Choose a CUDA device per local MPI rank.
    int device_count = 0;
    cudaGetDeviceCount(&device_count);
    int device = 0;
    if (device_count > 0) {
        MPI_Comm node_comm;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);
        int local_rank = 0;
        MPI_Comm_rank(node_comm, &local_rank);
        MPI_Comm_free(&node_comm);
        device = local_rank % device_count;
    }
    if (device_count > 0) {
        cudaSetDevice(device);
    }

    // Build local static mesh (host, OpenMP parallel).
    std::vector<int> h_mat_idx, h_num_conn, h_conn_idx;
    std::vector<double> h_conn_flux;
    buildLocalMesh(rank, size, n_elems_root, h_mat_idx, h_num_conn, h_conn_idx, h_conn_flux);

    // Materials (identical ordering to the original benchmark).
    std::vector<Material> h_materials;
    h_materials.push_back(Material{0.8, 0.0});
    h_materials.push_back(Material{0.8, 0.5});
    h_materials.push_back(Material{0.8, -0.5});

    // Device buffers.
    Material* d_materials = nullptr;
    cudaMalloc(&d_materials, h_materials.size() * sizeof(Material));
    cudaMemcpy(d_materials, h_materials.data(), h_materials.size() * sizeof(Material), cudaMemcpyHostToDevice);

    int* d_mat_idx = nullptr;
    int* d_num_conn = nullptr;
    int* d_conn_idx = nullptr;
    double* d_conn_flux = nullptr;
    const size_t alloc_elems = std::max<size_t>(local_elems, 1);
    cudaMalloc(&d_mat_idx, alloc_elems * sizeof(int));
    cudaMalloc(&d_num_conn, alloc_elems * sizeof(int));
    cudaMalloc(&d_conn_idx, alloc_elems * MAX_CONNECTIONS * sizeof(int));
    cudaMalloc(&d_conn_flux, alloc_elems * MAX_CONNECTIONS * sizeof(double));
    if (local_elems > 0) {
        cudaMemcpy(d_mat_idx, h_mat_idx.data(), local_elems * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_num_conn, h_num_conn.data(), local_elems * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_conn_idx, h_conn_idx.data(), local_elems * MAX_CONNECTIONS * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_conn_flux, h_conn_flux.data(), local_elems * MAX_CONNECTIONS * sizeof(double), cudaMemcpyHostToDevice);
    }

    double* d_energy[2] = {nullptr, nullptr};
    double* d_flux[2] = {nullptr, nullptr};
    const size_t pad_alloc = std::max<size_t>(padded_elems, 1);
    for (int b = 0; b < 2; ++b) {
        cudaMalloc(&d_energy[b], pad_alloc * sizeof(double));
        cudaMalloc(&d_flux[b], pad_alloc * sizeof(double));
        cudaMemset(d_energy[b], 0, pad_alloc * sizeof(double));
        cudaMemset(d_flux[b], 0, pad_alloc * sizeof(double));
    }

    // Pinned host halo buffers.
    double* send_top = nullptr;
    double* send_bottom = nullptr;
    double* recv_top = nullptr;
    double* recv_bottom = nullptr;
    if (n_rows > 0) {
        cudaMallocHost(&send_top, static_cast<size_t>(n_elems_root) * sizeof(double));
        cudaMallocHost(&send_bottom, static_cast<size_t>(n_elems_root) * sizeof(double));
        cudaMallocHost(&recv_top, static_cast<size_t>(n_elems_root) * sizeof(double));
        cudaMallocHost(&recv_bottom, static_cast<size_t>(n_elems_root) * sizeof(double));
    }

    int curBuf = 0;
    const int blockSize = 256;
    const int gridSize = static_cast<int>((local_elems + blockSize - 1) / blockSize);

    if (rank == 0) {
        const size_t static_mem = static_cast<size_t>(n_elems) * sizeof(ElementStatic);
        const size_t dynamic_mem = static_cast<size_t>(n_elems) * sizeof(ElementDynamic) * 2;
        const size_t total_mem = static_mem + dynamic_mem;
        printf("Memory usage: %.2f MB (static: %.2f MB, dynamic: %.2f MB)\n",
               total_mem / (1024.0 * 1024.0),
               static_mem / (1024.0 * 1024.0),
               dynamic_mem / (1024.0 * 1024.0));
        printf("\n");
        printf("Running simulation...\n");
    }

    MPI_Barrier(MPI_COMM_WORLD);
    std::chrono::high_resolution_clock::time_point start;
    if (rank == 0) start = std::chrono::high_resolution_clock::now();

    for (int iter = 0; iter < n_iters; ++iter) {
        if (n_rows > 0) {
            double* cur_energy = d_energy[curBuf];

            if (neighbor_up != MPI_PROC_NULL) {
                cudaMemcpy(send_top, cur_energy + n_elems_root,
                           static_cast<size_t>(n_elems_root) * sizeof(double),
                           cudaMemcpyDeviceToHost);
            }
            if (neighbor_down != MPI_PROC_NULL) {
                cudaMemcpy(send_bottom,
                           cur_energy + static_cast<size_t>(n_rows) * n_elems_root,
                           static_cast<size_t>(n_elems_root) * sizeof(double),
                           cudaMemcpyDeviceToHost);
            }

            // Exchange top row with upper neighbor and bottom row with lower.
            MPI_Sendrecv(send_top, n_elems_root, MPI_DOUBLE, neighbor_up, 0,
                         recv_bottom, n_elems_root, MPI_DOUBLE, neighbor_down, 0,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Sendrecv(send_bottom, n_elems_root, MPI_DOUBLE, neighbor_down, 1,
                         recv_top, n_elems_root, MPI_DOUBLE, neighbor_up, 1,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);

            if (neighbor_up != MPI_PROC_NULL) {
                cudaMemcpy(cur_energy, recv_top,
                           static_cast<size_t>(n_elems_root) * sizeof(double),
                           cudaMemcpyHostToDevice);
            }
            if (neighbor_down != MPI_PROC_NULL) {
                cudaMemcpy(cur_energy + static_cast<size_t>(n_rows + 1) * n_elems_root,
                           recv_bottom,
                           static_cast<size_t>(n_elems_root) * sizeof(double),
                           cudaMemcpyHostToDevice);
            }

            if (local_elems > 0) {
                simulateKernel<<<gridSize, blockSize>>>(
                    d_mat_idx, d_num_conn, d_conn_idx, d_conn_flux,
                    d_energy[curBuf], d_flux[curBuf],
                    d_energy[curBuf ^ 1], d_flux[curBuf ^ 1],
                    d_materials, static_cast<int>(local_elems), n_elems_root);
            }
        }
        curBuf ^= 1;
    }
    if (device_count > 0) {
        cudaDeviceSynchronize();
    }

    MPI_Barrier(MPI_COMM_WORLD);
    long duration_ms = 0;
    if (rank == 0) {
        auto end = std::chrono::high_resolution_clock::now();
        duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
        printf("Computation time: %ld ms\n", duration_ms);

        const int n_measured_iters = std::max(n_iters - 1, 1);
        const double time_per_iter = static_cast<double>(duration_ms) / n_measured_iters;
        const double giga_elems_per_sec = (n_measured_iters * n_elems) / (duration_ms / 1000.0) / 1e9;
        const double gflops = giga_elems_per_sec * 22.0;

        printf("Performance:\n");
        printf("  Time per iteration: %.4f ms\n", time_per_iter);
        printf("  Elements/sec: %.4f GigaElements/s\n", giga_elems_per_sec);
        printf("  Performance: %.4f GFLOPS\n", gflops);
    }

    // Copy owned state back to the host for hashing/output.
    std::vector<double> host_energy(local_elems, 0.0);
    std::vector<double> host_flux(local_elems, 0.0);
    if (local_elems > 0) {
        cudaMemcpy(host_energy.data(), d_energy[curBuf] + n_elems_root,
                   local_elems * sizeof(double), cudaMemcpyDeviceToHost);
        cudaMemcpy(host_flux.data(), d_flux[curBuf] + n_elems_root,
                   local_elems * sizeof(double), cudaMemcpyDeviceToHost);
    }

    // Compute global result hash: XOR contributions preserve exact value across ranks.
    uint64_t local_hash = 0;
    const uint64_t global_base = static_cast<uint64_t>(x_start) * n_elems_root;
    #pragma omp parallel for schedule(static) reduction(^:local_hash)
    for (size_t i = 0; i < local_elems; ++i) {
        uint64_t e_bits = 0;
        uint64_t f_bits = 0;
        std::memcpy(&e_bits, &host_energy[i], sizeof(uint64_t));
        std::memcpy(&f_bits, &host_flux[i], sizeof(uint64_t));
        const uint64_t gi = global_base + static_cast<uint64_t>(i);
        local_hash ^= (e_bits + gi) * 0x9e3779b97f4a7c15ULL;
        local_hash ^= (f_bits + gi) * 0xbf58476d1ce4e5b9ULL;
    }
    uint64_t global_hash = 0;
    MPI_Reduce(&local_hash, &global_hash, 1, MPI_UINT64_T, MPI_BXOR, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("  Result hash: %016lX\n", global_hash);
        printf("\n");
    }

    // Gather owned results onto rank 0 in global element order when needed.
    std::vector<int> counts, displs;
    std::vector<double> all_energy;
    std::vector<double> all_flux;
    if (printResults || validate) {
        if (rank == 0) {
            counts.resize(size);
            displs.resize(size);
            for (int r = 0; r < size; ++r) {
                const int rows = ownedNumRows(r, n_elems_root, size);
                counts[r] = rows * n_elems_root;
                displs[r] = ownedStartRow(r, n_elems_root, size) * n_elems_root;
            }
            all_energy.resize(n_elems);
            if (validate) all_flux.resize(n_elems);
        }
        MPI_Gatherv(host_energy.data(), static_cast<int>(local_elems), MPI_DOUBLE,
                    rank == 0 ? all_energy.data() : nullptr,
                    rank == 0 ? counts.data() : nullptr,
                    rank == 0 ? displs.data() : nullptr,
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (validate) {
            MPI_Gatherv(host_flux.data(), static_cast<int>(local_elems), MPI_DOUBLE,
                        rank == 0 ? all_flux.data() : nullptr,
                        rank == 0 ? counts.data() : nullptr,
                        rank == 0 ? displs.data() : nullptr,
                        MPI_DOUBLE, 0, MPI_COMM_WORLD);
        }
    }

    int exit_code = 0;
    if (rank == 0) {
        if (printResults) {
            print_results(all_energy, "ElementEnergy");
        }
        if (validate) {
            bool valid = validateResultsVectors(all_energy, all_flux);
            if (!valid) exit_code = 1;
        }
    }

    // Cleanup.
    if (n_rows > 0) {
        cudaFreeHost(send_top);
        cudaFreeHost(send_bottom);
        cudaFreeHost(recv_top);
        cudaFreeHost(recv_bottom);
    }
    for (int b = 0; b < 2; ++b) {
        cudaFree(d_energy[b]);
        cudaFree(d_flux[b]);
    }
    cudaFree(d_mat_idx);
    cudaFree(d_num_conn);
    cudaFree(d_conn_idx);
    cudaFree(d_conn_flux);
    cudaFree(d_materials);

    MPI_Bcast(&exit_code, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return exit_code;
}
