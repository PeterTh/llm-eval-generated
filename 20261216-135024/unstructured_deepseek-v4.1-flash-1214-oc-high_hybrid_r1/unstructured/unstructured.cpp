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

// Static connectivity information for each element (host-side reference layout)
struct ElementStatic {
    idx_t material_idx;
    idx_t num_connections;
    idx_t connected_idx[MAX_CONNECTIONS];     // Indices of connected elements
    val_t connected_flux[MAX_CONNECTIONS];    // Flux coefficients for each connection
};

// Compact static connectivity layout used on the accelerator
struct DeviceElementStatic {
    uint32_t material_idx;
    uint32_t num_connections;
    uint32_t connected_idx[MAX_CONNECTIONS];
    val_t connected_flux[MAX_CONNECTIONS];
};

// Dynamic state for each element
struct ElementDynamic {
    val_t current_energy;
    val_t total_flux;
};

// Distributed world state (one accelerator slice per MPI rank)
struct World {
    std::vector<Material> materials;
    std::vector<DeviceElementStatic> elements_static;

    int n_elems_root = 0;
    int rank = 0;
    int size = 1;
    int top_rank = MPI_PROC_NULL;
    int bottom_rank = MPI_PROC_NULL;

    int64_t start_x = 0;
    int64_t end_x = 0;
    int64_t local_rows = 0;
    size_t local_elems = 0;
    size_t padded_elems = 0;

    DeviceElementStatic* d_static = nullptr;
    Material* d_materials = nullptr;
    ElementDynamic* d_dyn[2] = {nullptr, nullptr};
    ElementDynamic* d_cur = nullptr;
    ElementDynamic* d_next = nullptr;

    double* h_send_first = nullptr;
    double* h_send_last = nullptr;
    double* h_recv_top = nullptr;
    double* h_recv_bottom = nullptr;

    cudaStream_t stream = nullptr;
};

// Material type IDs
constexpr idx_t DEFAULT_MAT_ID = 0;
constexpr idx_t INFLOW_MAT_ID = 1;
constexpr idx_t OUTFLOW_MAT_ID = 2;

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                        \
                    cudaGetErrorString(err__), __FILE__, __LINE__);            \
            MPI_Abort(MPI_COMM_WORLD, 1);                                      \
        }                                                                      \
    } while (0)

// Determine which rank owns a given global x row for a contiguous row partition.
static inline int ownerRankForRow(int64_t x, int n, int size) {
    if (x < 0 || x >= n) {
        return MPI_PROC_NULL;
    }
    return static_cast<int>(((x + 1) * static_cast<int64_t>(size) - 1) / n);
}

// Build the local slice of the 2D square unstructured mesh.
void buildSquare2D(World& world, const int n_elems_root, int rank, int size) {
    world.n_elems_root = n_elems_root;
    world.rank = rank;
    world.size = size;

    const int64_t n = n_elems_root;
    world.start_x = (n * rank) / size;
    world.end_x = (n * (rank + 1)) / size;
    world.local_rows = world.end_x - world.start_x;
    world.local_elems = static_cast<size_t>(world.local_rows) * static_cast<size_t>(n);
    world.padded_elems = static_cast<size_t>(world.local_rows + 2) * static_cast<size_t>(n);

    world.top_rank = ownerRankForRow(world.start_x - 1, n_elems_root, size);
    world.bottom_rank = ownerRankForRow(world.end_x, n_elems_root, size);

    // Initialize materials
    world.materials.clear();
    world.materials.emplace_back(Material{0.8, 0.0});    // Default material
    world.materials.emplace_back(Material{0.8, 0.5});    // Inflow material
    world.materials.emplace_back(Material{0.8, -0.5});   // Outflow material

    world.elements_static.resize(world.local_elems);

    const int n_int = n_elems_root;
    const int offsets[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

    // Build connectivity for all locally owned rows in parallel on the host.
    #pragma omp parallel for collapse(2) schedule(static)
    for (int64_t row = 0; row < world.local_rows; ++row) {
        for (int y = 0; y < n_int; ++y) {
            const int64_t x = world.start_x + row;
            const size_t idx = static_cast<size_t>(row) * static_cast<size_t>(n) +
                               static_cast<size_t>(y);

            DeviceElementStatic elem{};
            elem.material_idx = static_cast<uint32_t>(DEFAULT_MAT_ID);
            elem.num_connections = 0;

            for (int k = 0; k < 4; ++k) {
                const int64_t nx = x + offsets[k][0];
                const int64_t ny = y + offsets[k][1];
                if (nx >= 0 && nx < n && ny >= 0 && ny < n) {
                    const uint64_t neighbor_idx =
                        static_cast<uint64_t>((nx - world.start_x + 1) * n + ny);
                    const uint32_t c = elem.num_connections++;
                    elem.connected_idx[c] = static_cast<uint32_t>(neighbor_idx);
                    elem.connected_flux[c] = 1.0;
                }
            }
            world.elements_static[idx] = elem;
        }
    }

    // Set corner elements as inflow/outflow to create interesting dynamics
    if (world.local_rows > 0 && world.start_x == 0) {
        world.elements_static[0 * static_cast<size_t>(n) + 0].material_idx =
            static_cast<uint32_t>(INFLOW_MAT_ID);
        world.elements_static[0 * static_cast<size_t>(n) + (n - 1)].material_idx =
            static_cast<uint32_t>(OUTFLOW_MAT_ID);
    }
    if (world.local_rows > 0 && world.end_x == n) {
        const int64_t last_row = world.local_rows - 1;
        world.elements_static[static_cast<size_t>(last_row) * static_cast<size_t>(n) + 0]
            .material_idx = static_cast<uint32_t>(OUTFLOW_MAT_ID);
        world.elements_static[static_cast<size_t>(last_row) * static_cast<size_t>(n) +
                              static_cast<size_t>(n - 1)]
            .material_idx = static_cast<uint32_t>(INFLOW_MAT_ID);
    }
}

// Device kernel: update all locally owned elements.
__global__ void __launch_bounds__(256)
simulateKernel(const DeviceElementStatic* __restrict__ elem_static,
               const ElementDynamic* __restrict__ cur,
               ElementDynamic* __restrict__ nxt,
               const Material* __restrict__ materials,
               size_t local_elems, size_t padded_row_offset) {
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < local_elems; i += stride) {
        const DeviceElementStatic es = elem_static[i];
        const size_t p = i + padded_row_offset;
        const ElementDynamic this_dyn = cur[p];
        const Material mat = materials[es.material_idx];

        val_t total_flux = mat.external_flow;
        const uint32_t num_conn = es.num_connections;
        for (uint32_t j = 0; j < num_conn; ++j) {
            const uint32_t neighbor_idx = es.connected_idx[j];
            const ElementDynamic neighbor_dyn = cur[neighbor_idx];
            total_flux += (neighbor_dyn.current_energy - this_dyn.current_energy) *
                          mat.transfer_coeff * es.connected_flux[j] * 0.25;
        }

        ElementDynamic out;
        out.current_energy = this_dyn.current_energy + total_flux;
        out.total_flux = this_dyn.total_flux + fabs(total_flux);
        nxt[p] = out;
    }
}

// Allocate accelerator buffers and upload the local mesh.
void setupDevice(World& world, int device_id) {
    CUDA_CHECK(cudaSetDevice(device_id));
    CUDA_CHECK(cudaStreamCreateWithFlags(&world.stream, cudaStreamNonBlocking));

    if (world.local_elems > 0) {
        CUDA_CHECK(cudaMalloc(&world.d_static,
                              world.local_elems * sizeof(DeviceElementStatic)));
        CUDA_CHECK(cudaMemcpy(world.d_static, world.elements_static.data(),
                              world.local_elems * sizeof(DeviceElementStatic),
                              cudaMemcpyHostToDevice));
    }

    CUDA_CHECK(cudaMalloc(&world.d_materials,
                          world.materials.size() * sizeof(Material)));
    CUDA_CHECK(cudaMemcpy(world.d_materials, world.materials.data(),
                          world.materials.size() * sizeof(Material),
                          cudaMemcpyHostToDevice));

    const size_t dynamic_bytes = world.padded_elems * sizeof(ElementDynamic);
    CUDA_CHECK(cudaMalloc(&world.d_dyn[0], dynamic_bytes));
    CUDA_CHECK(cudaMalloc(&world.d_dyn[1], dynamic_bytes));
    CUDA_CHECK(cudaMemsetAsync(world.d_dyn[0], 0, dynamic_bytes, world.stream));
    CUDA_CHECK(cudaMemsetAsync(world.d_dyn[1], 0, dynamic_bytes, world.stream));
    CUDA_CHECK(cudaStreamSynchronize(world.stream));
    world.d_cur = world.d_dyn[0];
    world.d_next = world.d_dyn[1];

    if (world.local_rows > 0) {
        const size_t boundary_bytes =
            2 * static_cast<size_t>(world.n_elems_root) * sizeof(double);
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&world.h_send_first),
                                 boundary_bytes, cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&world.h_send_last),
                                 boundary_bytes, cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&world.h_recv_top),
                                 boundary_bytes, cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&world.h_recv_bottom),
                                 boundary_bytes, cudaHostAllocDefault));
        std::memset(world.h_send_first, 0, boundary_bytes);
        std::memset(world.h_send_last, 0, boundary_bytes);
        std::memset(world.h_recv_top, 0, boundary_bytes);
        std::memset(world.h_recv_bottom, 0, boundary_bytes);
    }
}

void teardownDevice(World& world) {
    if (world.d_static) CUDA_CHECK(cudaFree(world.d_static));
    if (world.d_materials) CUDA_CHECK(cudaFree(world.d_materials));
    if (world.d_dyn[0]) CUDA_CHECK(cudaFree(world.d_dyn[0]));
    if (world.d_dyn[1]) CUDA_CHECK(cudaFree(world.d_dyn[1]));
    if (world.h_send_first) CUDA_CHECK(cudaFreeHost(world.h_send_first));
    if (world.h_send_last) CUDA_CHECK(cudaFreeHost(world.h_send_last));
    if (world.h_recv_top) CUDA_CHECK(cudaFreeHost(world.h_recv_top));
    if (world.h_recv_bottom) CUDA_CHECK(cudaFreeHost(world.h_recv_bottom));
    if (world.stream) CUDA_CHECK(cudaStreamDestroy(world.stream));
}

// Exchange boundary rows (energies and fluxes) with neighboring MPI ranks.
void exchangeHalos(World& world, ElementDynamic* cur) {
    const size_t n = static_cast<size_t>(world.n_elems_root);
    const size_t row_bytes = 2 * n * sizeof(double);
    const int count = static_cast<int>(2 * n);

    const ElementDynamic* first_row = cur + n;
    const ElementDynamic* last_row = cur + static_cast<size_t>(world.local_rows) * n;
    ElementDynamic* top_halo = cur;
    ElementDynamic* bottom_halo = cur + static_cast<size_t>(world.local_rows + 1) * n;

    CUDA_CHECK(cudaMemcpyAsync(world.h_send_first, first_row, row_bytes,
                               cudaMemcpyDeviceToHost, world.stream));
    CUDA_CHECK(cudaMemcpyAsync(world.h_send_last, last_row, row_bytes,
                               cudaMemcpyDeviceToHost, world.stream));
    CUDA_CHECK(cudaStreamSynchronize(world.stream));

    // Exchange first owned row upward and receive first row from below (bottom halo).
    MPI_Sendrecv(world.h_send_first, count, MPI_DOUBLE, world.top_rank, 100,
                 world.h_recv_bottom, count, MPI_DOUBLE, world.bottom_rank, 100,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    // Exchange last owned row downward and receive last row from above (top halo).
    MPI_Sendrecv(world.h_send_last, count, MPI_DOUBLE, world.bottom_rank, 200,
                 world.h_recv_top, count, MPI_DOUBLE, world.top_rank, 200,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    CUDA_CHECK(cudaMemcpyAsync(top_halo, world.h_recv_top, row_bytes,
                               cudaMemcpyHostToDevice, world.stream));
    CUDA_CHECK(cudaMemcpyAsync(bottom_halo, world.h_recv_bottom, row_bytes,
                               cudaMemcpyHostToDevice, world.stream));
}

// Run simulation for n_iters iterations
void runSimulation(World& world, const int n_iters) {
    ElementDynamic* cur = world.d_cur;
    ElementDynamic* nxt = world.d_next;
    const size_t padded_row_offset = static_cast<size_t>(world.n_elems_root);

    const int threads = 256;
    int blocks = 0;
    if (world.local_elems > 0) {
        blocks = static_cast<int>((world.local_elems + threads - 1) / threads);
        if (blocks > 65535 * 32) blocks = 65535 * 32;
    }

    const bool has_neighbor =
        (world.top_rank != MPI_PROC_NULL || world.bottom_rank != MPI_PROC_NULL);

    for (int iter = 0; iter < n_iters; ++iter) {
        if (world.local_elems > 0) {
            simulateKernel<<<blocks, threads, 0, world.stream>>>(
                world.d_static, cur, nxt, world.d_materials,
                world.local_elems, padded_row_offset);
            CUDA_CHECK(cudaGetLastError());
        }

        std::swap(cur, nxt);

        if (iter + 1 < n_iters && world.local_rows > 0 && has_neighbor) {
            exchangeHalos(world, cur);
        }
    }

    world.d_cur = cur;
    world.d_next = nxt;
    if (world.local_elems > 0) {
        CUDA_CHECK(cudaStreamSynchronize(world.stream));
    }
}

// Gather the distributed results into global element order on rank 0.
void gatherResults(const World& world, int rank, int size,
                   std::vector<ElementDynamic>& globalOut) {
    const size_t n = static_cast<size_t>(world.n_elems_root);
    const size_t total_elems = n * n;

    std::vector<ElementDynamic> local_host;
    if (world.local_elems > 0) {
        local_host.resize(world.local_elems);
        CUDA_CHECK(cudaStreamSynchronize(world.stream));
        CUDA_CHECK(cudaMemcpy(local_host.data(), world.d_cur + n,
                              world.local_elems * sizeof(ElementDynamic),
                              cudaMemcpyDeviceToHost));
    }

    std::vector<int> counts(size);
    std::vector<int> disps(size);
    for (int r = 0; r < size; ++r) {
        const int64_t sx = (static_cast<int64_t>(n) * r) / size;
        const int64_t ex = (static_cast<int64_t>(n) * (r + 1)) / size;
        const size_t elems = static_cast<size_t>(ex - sx) * n;
        counts[r] = static_cast<int>(elems * sizeof(ElementDynamic));
        disps[r] = static_cast<int>(static_cast<size_t>(sx) * n *
                                    sizeof(ElementDynamic));
    }

    if (rank == 0) {
        globalOut.resize(total_elems);
    }

    const int local_bytes =
        static_cast<int>(world.local_elems * sizeof(ElementDynamic));
    MPI_Gatherv(world.local_elems > 0 ? local_host.data() : nullptr,
                local_bytes, MPI_BYTE,
                rank == 0 ? globalOut.data() : nullptr,
                counts.data(), disps.data(), MPI_BYTE, 0, MPI_COMM_WORLD);
}

// Validate simulation results
bool validateResults(const World& world,
                     const std::vector<ElementDynamic>& elements) {
    (void)world;
    val_t energy_sum = 0.0;
    val_t flux_sum = 0.0;
    val_t energy_max = std::numeric_limits<val_t>::lowest();
    val_t energy_min = std::numeric_limits<val_t>::max();

    for (const auto& elem : elements) {
        energy_sum += elem.current_energy;
        flux_sum += elem.total_flux;
        energy_max = std::max(elem.current_energy, energy_max);
        energy_min = std::min(elem.current_energy, energy_min);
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

// Compute a simple hash of the results for verification
uint64_t computeHash(const std::vector<ElementDynamic>& elements) {
    uint64_t hash = 0;
    const size_t count = elements.size();
    #pragma omp parallel for reduction(^:hash) schedule(static)
    for (size_t i = 0; i < count; ++i) {
        // Simple hash combining energy and flux values
        const uint64_t* e_ptr = reinterpret_cast<const uint64_t*>(&elements[i].current_energy);
        const uint64_t* f_ptr = reinterpret_cast<const uint64_t*>(&elements[i].total_flux);
        uint64_t h = (*e_ptr + i) * 0x9e3779b97f4a7c15ULL;
        h ^= (*f_ptr + i) * 0xbf58476d1ce4e5b9ULL;
        hash ^= h;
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

    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int n_elems_root = 512;
    int n_iters = 10;
    bool validate = false;
    bool printResults = false;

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

    if (rank == 0) {
        printf("Unstructured Mesh Energy Transfer Benchmark\n");
        printf("============================================\n");
        printf("Grid size: %d x %d = %d elements\n", n_elems_root, n_elems_root, n_elems);
        printf("Iterations: %d\n", n_iters);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("\n");
    }

    const int omp_threads = std::min(omp_get_max_threads(), 16);
    omp_set_num_threads(omp_threads);

    // Build the unstructured mesh slice for this rank
    if (rank == 0) {
        printf("Building unstructured mesh...\n");
    }
    World world;
    buildSquare2D(world, n_elems_root, rank, size);

    // Calculate memory usage (global mesh size)
    if (rank == 0) {
        const size_t total_n_elems = static_cast<size_t>(n_elems_root) *
                                     static_cast<size_t>(n_elems_root);
        const size_t static_mem = total_n_elems * sizeof(ElementStatic);
        const size_t dynamic_mem = total_n_elems * sizeof(ElementDynamic) * 2;
        const size_t total_mem = static_mem + dynamic_mem;
        printf("Memory usage: %.2f MB (static: %.2f MB, dynamic: %.2f MB)\n",
               total_mem / (1024.0 * 1024.0),
               static_mem / (1024.0 * 1024.0),
               dynamic_mem / (1024.0 * 1024.0));
        printf("\n");
    }

    // Assign accelerators across ranks on each node
    int local_rank = rank;
    MPI_Comm node_comm = MPI_COMM_NULL;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0,
                        MPI_INFO_NULL, &node_comm);
    MPI_Comm_rank(node_comm, &local_rank);
    MPI_Comm_free(&node_comm);

    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count == 0) {
        if (rank == 0) {
            fprintf(stderr, "ERROR: No CUDA devices available\n");
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const int device_id = local_rank % device_count;

    setupDevice(world, device_id);

    // Run simulation
    if (rank == 0) {
        printf("Running simulation...\n");
    }
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    runSimulation(world, n_iters);

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    auto local_duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    long duration_ms = 0;
    MPI_Reduce(&local_duration_ms, &duration_ms, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Computation time: %ld ms\n", duration_ms);

        // Calculate performance metrics
        const int n_measured_iters = std::max(n_iters - 1, 1);
        const double time_per_iter = static_cast<double>(duration_ms) / n_measured_iters;
        const double giga_elems_per_sec =
            (n_measured_iters * n_elems) / (duration_ms / 1000.0) / 1e9;

        // Approximate FLOPS: ~22 FLOPS per element per iteration (from reference)
        const double gflops = giga_elems_per_sec * 22.0;

        printf("Performance:\n");
        printf("  Time per iteration: %.4f ms\n", time_per_iter);
        printf("  Elements/sec: %.4f GigaElements/s\n", giga_elems_per_sec);
        printf("  Performance: %.4f GFLOPS\n", gflops);
    }

    // Gather distributed state onto rank 0 for output and validation
    std::vector<ElementDynamic> globalResults;
    gatherResults(world, rank, size, globalResults);

    int exit_code = 0;
    if (rank == 0) {
        // Compute hash for verification
        const uint64_t hash = computeHash(globalResults);
        printf("  Result hash: %016lX\n", hash);
        printf("\n");

        // Print results for external validation
        if (printResults) {
            std::vector<double> energyData;
            energyData.reserve(globalResults.size());
            for (const auto& elem : globalResults) {
                energyData.push_back(elem.current_energy);
            }
            print_results(energyData, "ElementEnergy");
        }

        // Validation
        if (validate) {
            bool valid = validateResults(world, globalResults);
            if (!valid) {
                exit_code = 1;
            }
        }
    }

    teardownDevice(world);
    MPI_Finalize();
    return exit_code;
}
