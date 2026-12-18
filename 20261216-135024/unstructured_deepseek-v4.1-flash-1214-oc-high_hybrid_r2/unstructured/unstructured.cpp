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
#include <omp.h>
#include <cuda_runtime.h>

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

// Material type IDs
constexpr idx_t DEFAULT_MAT_ID = 0;
constexpr idx_t INFLOW_MAT_ID = 1;
constexpr idx_t OUTFLOW_MAT_ID = 2;

static inline void cudaCheck(cudaError_t err, const char* what, int rank) {
    if (err != cudaSuccess) {
        fprintf(stderr, "Rank %d CUDA error in %s: %s\n", rank, what,
                cudaGetErrorString(err));
        fflush(stderr);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

// CUDA kernel: update all locally owned elements.
// Every output element depends only on the current state, so elements are
// completely independent and read/write disjoint locations.
__global__ void updateElementsKernel(
    const uint32_t* __restrict__ material_idx,
    const uint8_t* __restrict__ num_connections,
    const idx_t* __restrict__ conn_idx,
    const val_t* __restrict__ conn_flux,
    const Material* __restrict__ materials,
    const val_t* __restrict__ cur_energy,
    const val_t* __restrict__ cur_flux,
    val_t* __restrict__ next_energy,
    val_t* __restrict__ next_flux,
    const int n_local,
    const int n_root)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_local) return;

    const size_t padded_idx = static_cast<size_t>(i) + static_cast<size_t>(n_root);
    const val_t this_energy = cur_energy[padded_idx];
    const Material mat = materials[material_idx[i]];

    val_t total_flux = mat.external_flow;
    const int nconn = static_cast<int>(num_connections[i]);
    for (int j = 0; j < nconn; ++j) {
        const size_t slot = static_cast<size_t>(j) * static_cast<size_t>(n_local) +
                            static_cast<size_t>(i);
        const idx_t neighbor_idx = conn_idx[slot];
        total_flux += (cur_energy[neighbor_idx] - this_energy) *
                      mat.transfer_coeff * conn_flux[slot] * 0.25;
    }

    next_energy[padded_idx] = this_energy + total_flux;
    next_flux[padded_idx] = cur_flux[padded_idx] + fabs(total_flux);
}

// Per-rank local domain and device buffers
struct LocalMesh {
    int n_root = 0;
    int local_rows = 0;
    int local_count = 0;
    int row_start = 0;
    int row_end = 0;

    int rank = 0;
    int nranks = 1;
    bool has_up = false;
    bool has_down = false;

    uint32_t* d_material_idx = nullptr;
    uint8_t* d_num_connections = nullptr;
    idx_t* d_conn_idx = nullptr;
    val_t* d_conn_flux = nullptr;
    Material* d_materials = nullptr;

    val_t* d_energy[2] = {nullptr, nullptr};
    val_t* d_flux[2] = {nullptr, nullptr};
    size_t padded_count = 0;
    int current = 0;

    cudaStream_t stream = nullptr;

    // Pinned host staging buffers for halo exchange
    val_t* h_send_first = nullptr;
    val_t* h_send_last = nullptr;
    val_t* h_recv_up = nullptr;
    val_t* h_recv_down = nullptr;
};

static constexpr int TAG_UP_ROW = 11;
static constexpr int TAG_DOWN_ROW = 12;

// Build the portion of the 2D unstructured mesh owned by this MPI rank.
// Each element is stored in a structure-of-arrays layout for coalesced access.
void buildLocalMesh(LocalMesh& mesh, const int n_root, const int rank, const int nranks) {
    mesh.n_root = n_root;
    mesh.rank = rank;
    mesh.nranks = nranks;

    const int base = n_root / nranks;
    const int rem = n_root % nranks;
    const int my_rows = base + (rank < rem ? 1 : 0);
    const int start = rank * base + std::min(rank, rem);

    mesh.local_rows = my_rows;
    mesh.row_start = start;
    mesh.row_end = start + my_rows;
    mesh.local_count = my_rows * n_root;
    mesh.has_up = (start > 0);
    mesh.has_down = (mesh.row_end < n_root);

    if (mesh.local_count == 0) {
        // No elements owned; still keep material data available for uniformity
        return;
    }

    const size_t n_local = static_cast<size_t>(mesh.local_count);
    std::vector<uint32_t> h_material_idx(n_local);
    std::vector<uint8_t> h_num_connections(n_local);
    std::vector<idx_t> h_conn_idx(static_cast<size_t>(MAX_CONNECTIONS) * n_local, 0);
    std::vector<val_t> h_conn_flux(static_cast<size_t>(MAX_CONNECTIONS) * n_local, 0.0);

    const int offsets[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < mesh.local_count; ++i) {
        const int lx = i / n_root;
        const int y = i - lx * n_root;
        const int x = start + lx;

        uint32_t mat = static_cast<uint32_t>(DEFAULT_MAT_ID);
        if (x == 0 && y == 0)                 mat = static_cast<uint32_t>(INFLOW_MAT_ID);
        if (x == 0 && y == n_root - 1)        mat = static_cast<uint32_t>(OUTFLOW_MAT_ID);
        if (x == n_root - 1 && y == 0)        mat = static_cast<uint32_t>(OUTFLOW_MAT_ID);
        if (x == n_root - 1 && y == n_root - 1) mat = static_cast<uint32_t>(INFLOW_MAT_ID);
        h_material_idx[i] = mat;

        int cnt = 0;
        for (int k = 0; k < 4; ++k) {
            const int nx = x + offsets[k][0];
            const int ny = y + offsets[k][1];
            if (nx >= 0 && nx < n_root && ny >= 0 && ny < n_root) {
                // Local padded index (owned rows start at padded row 1)
                const size_t local_nb =
                    static_cast<size_t>(nx - start + 1) * static_cast<size_t>(n_root) +
                    static_cast<size_t>(ny);
                const size_t slot = static_cast<size_t>(cnt) * n_local + static_cast<size_t>(i);
                h_conn_idx[slot] = local_nb;
                h_conn_flux[slot] = 1.0;
                ++cnt;
            }
        }
        h_num_connections[i] = static_cast<uint8_t>(cnt);
    }

    const std::vector<Material> h_materials = {
        Material{0.8, 0.0},
        Material{0.8, 0.5},
        Material{0.8, -0.5}
    };

    cudaCheck(cudaMalloc(&mesh.d_material_idx, n_local * sizeof(uint32_t)), "malloc material", rank);
    cudaCheck(cudaMalloc(&mesh.d_num_connections, n_local * sizeof(uint8_t)), "malloc nconn", rank);
    cudaCheck(cudaMalloc(&mesh.d_conn_idx,
                         static_cast<size_t>(MAX_CONNECTIONS) * n_local * sizeof(idx_t)),
              "malloc conn_idx", rank);
    cudaCheck(cudaMalloc(&mesh.d_conn_flux,
                         static_cast<size_t>(MAX_CONNECTIONS) * n_local * sizeof(val_t)),
              "malloc conn_flux", rank);
    cudaCheck(cudaMalloc(&mesh.d_materials, h_materials.size() * sizeof(Material)), "malloc mats", rank);

    cudaCheck(cudaMemcpyAsync(mesh.d_material_idx, h_material_idx.data(),
                              n_local * sizeof(uint32_t), cudaMemcpyHostToDevice, mesh.stream),
              "copy material", rank);
    cudaCheck(cudaMemcpyAsync(mesh.d_num_connections, h_num_connections.data(),
                              n_local * sizeof(uint8_t), cudaMemcpyHostToDevice, mesh.stream),
              "copy nconn", rank);
    cudaCheck(cudaMemcpyAsync(mesh.d_conn_idx, h_conn_idx.data(),
                              static_cast<size_t>(MAX_CONNECTIONS) * n_local * sizeof(idx_t),
                              cudaMemcpyHostToDevice, mesh.stream),
              "copy conn_idx", rank);
    cudaCheck(cudaMemcpyAsync(mesh.d_conn_flux, h_conn_flux.data(),
                              static_cast<size_t>(MAX_CONNECTIONS) * n_local * sizeof(val_t),
                              cudaMemcpyHostToDevice, mesh.stream),
              "copy conn_flux", rank);
    cudaCheck(cudaMemcpyAsync(mesh.d_materials, h_materials.data(),
                              h_materials.size() * sizeof(Material),
                              cudaMemcpyHostToDevice, mesh.stream),
              "copy mats", rank);

    mesh.padded_count = static_cast<size_t>(mesh.local_rows + 2) * static_cast<size_t>(n_root);
    for (int b = 0; b < 2; ++b) {
        cudaCheck(cudaMalloc(&mesh.d_energy[b], mesh.padded_count * sizeof(val_t)), "malloc energy", rank);
        cudaCheck(cudaMalloc(&mesh.d_flux[b], mesh.padded_count * sizeof(val_t)), "malloc flux", rank);
        cudaCheck(cudaMemsetAsync(mesh.d_energy[b], 0, mesh.padded_count * sizeof(val_t), mesh.stream),
                  "memset energy", rank);
        cudaCheck(cudaMemsetAsync(mesh.d_flux[b], 0, mesh.padded_count * sizeof(val_t), mesh.stream),
                  "memset flux", rank);
    }

    if (mesh.has_up || mesh.has_down) {
        const size_t row_bytes = static_cast<size_t>(n_root) * sizeof(val_t);
        cudaCheck(cudaMallocHost(&mesh.h_send_first, row_bytes), "malloc host send_first", rank);
        cudaCheck(cudaMallocHost(&mesh.h_send_last, row_bytes), "malloc host send_last", rank);
        cudaCheck(cudaMallocHost(&mesh.h_recv_up, row_bytes), "malloc host recv_up", rank);
        cudaCheck(cudaMallocHost(&mesh.h_recv_down, row_bytes), "malloc host recv_down", rank);
    }

    cudaCheck(cudaStreamSynchronize(mesh.stream), "init sync", rank);
}

// Run simulation for n_iters iterations using CUDA for local elements and
// MPI halo exchange for rows bordering neighboring ranks.
void runSimulation(LocalMesh& mesh, const int n_iters) {
    const int n_root = mesh.n_root;
    const int n_local = mesh.local_count;
    const size_t row_bytes = static_cast<size_t>(n_root) * sizeof(val_t);

    for (int iter = 0; iter < n_iters; ++iter) {
        const int cur = mesh.current;
        const int nxt = 1 - cur;

        if (n_local > 0) {
            constexpr int block_size = 256;
            const int grid_size = (n_local + block_size - 1) / block_size;
            updateElementsKernel<<<grid_size, block_size, 0, mesh.stream>>>(
                mesh.d_material_idx, mesh.d_num_connections,
                mesh.d_conn_idx, mesh.d_conn_flux, mesh.d_materials,
                mesh.d_energy[cur], mesh.d_flux[cur],
                mesh.d_energy[nxt], mesh.d_flux[nxt],
                n_local, n_root);
        }

        // Halo exchange is only needed if another iteration follows
        if ((mesh.has_up || mesh.has_down) && (iter + 1 < n_iters)) {
            // Copy new owned boundary rows to host staging buffers
            cudaCheck(cudaMemcpyAsync(mesh.h_send_first,
                                      mesh.d_energy[nxt] + static_cast<size_t>(n_root),
                                      row_bytes, cudaMemcpyDeviceToHost, mesh.stream),
                      "copy send_first", mesh.rank);
            cudaCheck(cudaMemcpyAsync(mesh.h_send_last,
                                      mesh.d_energy[nxt] +
                                          static_cast<size_t>(mesh.local_rows) * n_root,
                                      row_bytes, cudaMemcpyDeviceToHost, mesh.stream),
                      "copy send_last", mesh.rank);
            cudaCheck(cudaStreamSynchronize(mesh.stream), "kernel/exchange sync", mesh.rank);

            MPI_Request reqs[4];
            int nreq = 0;
            if (mesh.has_up) {
                MPI_Irecv(mesh.h_recv_up, n_root, MPI_DOUBLE, mesh.rank - 1,
                          TAG_DOWN_ROW, MPI_COMM_WORLD, &reqs[nreq++]);
            }
            if (mesh.has_down) {
                MPI_Irecv(mesh.h_recv_down, n_root, MPI_DOUBLE, mesh.rank + 1,
                          TAG_UP_ROW, MPI_COMM_WORLD, &reqs[nreq++]);
            }
            if (mesh.has_up) {
                MPI_Isend(mesh.h_send_first, n_root, MPI_DOUBLE, mesh.rank - 1,
                          TAG_UP_ROW, MPI_COMM_WORLD, &reqs[nreq++]);
            }
            if (mesh.has_down) {
                MPI_Isend(mesh.h_send_last, n_root, MPI_DOUBLE, mesh.rank + 1,
                          TAG_DOWN_ROW, MPI_COMM_WORLD, &reqs[nreq++]);
            }
            MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);

            if (mesh.has_up) {
                cudaCheck(cudaMemcpyAsync(mesh.d_energy[nxt], mesh.h_recv_up,
                                          row_bytes, cudaMemcpyHostToDevice, mesh.stream),
                          "copy halo up", mesh.rank);
            }
            if (mesh.has_down) {
                cudaCheck(cudaMemcpyAsync(
                              mesh.d_energy[nxt] +
                                  static_cast<size_t>(mesh.local_rows + 1) * n_root,
                              mesh.h_recv_down, row_bytes,
                              cudaMemcpyHostToDevice, mesh.stream),
                          "copy halo down", mesh.rank);
            }
        }

        mesh.current = nxt;
    }

    cudaCheck(cudaStreamSynchronize(mesh.stream), "final sync", mesh.rank);
    cudaCheck(cudaGetLastError(), "kernel", mesh.rank);
}

// Validate simulation results using gathered global arrays (sequential order
// matches the reference implementation exactly).
bool validateResults(const std::vector<val_t>& energy, const std::vector<val_t>& flux) {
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

    // Check for numerical issues
    constexpr val_t energy_epsilon = 1e-8;

    if (!std::isfinite(energy_sum)) {
        printf("  ERROR: Energy sum is not finite\n");
        return false;
    }

    if (std::abs(energy_sum) > energy_epsilon) {
        printf("  WARNING: Energy sum diverged from 0 (expected conservation)\n");
        // Don't fail validation as this can happen with external flows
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

// Compute a simple hash of the results for verification.
// XOR is associative/commutative so the OpenMP reduction preserves the exact
// sequential hash value while parallelizing the reduction.
uint64_t computeHash(const std::vector<val_t>& energy, const std::vector<val_t>& flux) {
    uint64_t hash = 0;
    const size_t N = energy.size();
    #pragma omp parallel for schedule(static) reduction(^:hash)
    for (size_t i = 0; i < N; ++i) {
        uint64_t e_bits, f_bits;
        std::memcpy(&e_bits, &energy[i], sizeof(e_bits));
        std::memcpy(&f_bits, &flux[i], sizeof(f_bits));
        hash ^= (e_bits + i) * 0x9e3779b97f4a7c15ULL;
        hash ^= (f_bits + i) * 0xbf58476d1ce4e5b9ULL;
    }
    return hash;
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

    int rank = 0, nranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);

    int n_elems_root = 512;
    int n_iters = 10;
    bool validate = false;
    bool printResults = false;
    bool help = false;

    // Parse command line arguments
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
            help = true;
        } else {
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }
    if (help) {
        MPI_Finalize();
        return 0;
    }

    const int n_elems = n_elems_root * n_elems_root;

    // Assign an accelerator to each local rank on a node
    MPI_Comm local_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local_comm);
    int local_rank = 0;
    MPI_Comm_rank(local_comm, &local_rank);
    int dev_count = 0;
    cudaError_t cuerr = cudaGetDeviceCount(&dev_count);
    if (cuerr != cudaSuccess || dev_count <= 0) {
        if (rank == 0) {
            fprintf(stderr, "CUDA error: no usable GPU (%s)\n", cudaGetErrorString(cuerr));
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    cudaCheck(cudaSetDevice(local_rank % dev_count), "set device", rank);

    if (rank == 0) {
        printf("Unstructured Mesh Energy Transfer Benchmark\n");
        printf("============================================\n");
        printf("Grid size: %d x %d = %d elements\n", n_elems_root, n_elems_root, n_elems);
        printf("Iterations: %d\n", n_iters);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("\n");
        printf("Building unstructured mesh...\n");
    }

    LocalMesh mesh;
    cudaCheck(cudaStreamCreate(&mesh.stream), "stream create", rank);
    buildLocalMesh(mesh, n_elems_root, rank, nranks);

    if (rank == 0) {
        // Report the reference memory footprint of the mesh representation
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
    auto start = std::chrono::high_resolution_clock::now();
    runSimulation(mesh, n_iters);
    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    MPI_Allreduce(MPI_IN_PLACE, &duration_ms, 1, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);

    // Gather final owned states onto rank 0 in global element order
    const int n_local = mesh.local_count;
    std::vector<val_t> local_energy;
    std::vector<val_t> local_flux;
    if (n_local > 0) {
        local_energy.resize(static_cast<size_t>(n_local));
        local_flux.resize(static_cast<size_t>(n_local));
        const size_t owned_bytes = static_cast<size_t>(n_local) * sizeof(val_t);
        cudaCheck(cudaMemcpy(local_energy.data(),
                             mesh.d_energy[mesh.current] +
                                 static_cast<size_t>(mesh.n_root),
                             owned_bytes, cudaMemcpyDeviceToHost),
                  "copy final energy", rank);
        cudaCheck(cudaMemcpy(local_flux.data(),
                             mesh.d_flux[mesh.current] +
                                 static_cast<size_t>(mesh.n_root),
                             owned_bytes, cudaMemcpyDeviceToHost),
                  "copy final flux", rank);
    }

    std::vector<int> counts, displs;
    int* recv_counts_ptr = nullptr;
    int* recv_displs_ptr = nullptr;
    std::vector<val_t> global_energy, global_flux;
    if (rank == 0) {
        counts.resize(nranks);
        displs.resize(nranks);
        const int base = n_elems_root / nranks;
        const int rem = n_elems_root % nranks;
        int offset = 0;
        for (int r = 0; r < nranks; ++r) {
            const int rows = base + (r < rem ? 1 : 0);
            counts[r] = rows * n_elems_root;
            displs[r] = offset;
            offset += counts[r];
        }
        global_energy.resize(static_cast<size_t>(n_elems));
        global_flux.resize(static_cast<size_t>(n_elems));
        recv_counts_ptr = counts.data();
        recv_displs_ptr = displs.data();
    }
    MPI_Gatherv(local_energy.data(), n_local, MPI_DOUBLE,
                global_energy.data(), recv_counts_ptr, recv_displs_ptr,
                MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gatherv(local_flux.data(), n_local, MPI_DOUBLE,
                global_flux.data(), recv_counts_ptr, recv_displs_ptr,
                MPI_DOUBLE, 0, MPI_COMM_WORLD);

    int valid_flag = 1;

    if (rank == 0) {
        printf("Computation time: %ld ms\n", duration_ms);

        // Calculate performance metrics
        const int n_measured_iters = std::max(n_iters - 1, 1);
        const double time_per_iter = static_cast<double>(duration_ms) / n_measured_iters;
        const double giga_elems_per_sec =
            (n_measured_iters * static_cast<double>(n_elems)) / (duration_ms / 1000.0) / 1e9;

        // Approximate FLOPS: ~22 FLOPS per element per iteration (from reference)
        const double gflops = giga_elems_per_sec * 22.0;

        printf("Performance:\n");
        printf("  Time per iteration: %.4f ms\n", time_per_iter);
        printf("  Elements/sec: %.4f GigaElements/s\n", giga_elems_per_sec);
        printf("  Performance: %.4f GFLOPS\n", gflops);

        // Compute hash for verification
        const uint64_t hash = computeHash(global_energy, global_flux);
        printf("  Result hash: %016lX\n", hash);
        printf("\n");

        // Print results for external validation
        if (printResults) {
            print_results(global_energy, "ElementEnergy");
        }

        // Validation
        if (validate) {
            bool valid = validateResults(global_energy, global_flux);
            if (!valid) {
                valid_flag = 0;
            }
        }
    }

    MPI_Bcast(&valid_flag, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // Cleanup
    if (mesh.stream != nullptr) {
        cudaStreamDestroy(mesh.stream);
    }
    cudaFree(mesh.d_material_idx);
    cudaFree(mesh.d_num_connections);
    cudaFree(mesh.d_conn_idx);
    cudaFree(mesh.d_conn_flux);
    cudaFree(mesh.d_materials);
    for (int b = 0; b < 2; ++b) {
        cudaFree(mesh.d_energy[b]);
        cudaFree(mesh.d_flux[b]);
    }
    if (mesh.h_send_first) cudaFreeHost(mesh.h_send_first);
    if (mesh.h_send_last) cudaFreeHost(mesh.h_send_last);
    if (mesh.h_recv_up) cudaFreeHost(mesh.h_recv_up);
    if (mesh.h_recv_down) cudaFreeHost(mesh.h_recv_down);

    MPI_Comm_free(&local_comm);
    MPI_Finalize();

    return valid_flag ? 0 : 1;
}
