#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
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

// World state
struct World {
    std::vector<Material> materials;
    std::vector<ElementStatic> elements_static;
    std::vector<ElementDynamic> elements_dynamic;
    std::vector<ElementDynamic> elements_dynamic_swap;
    int grid_n = 0;
};

// Material type IDs
constexpr idx_t DEFAULT_MAT_ID = 0;
constexpr idx_t INFLOW_MAT_ID = 1;
constexpr idx_t OUTFLOW_MAT_ID = 2;

// Build a 2D square grid as an unstructured mesh
// This represents computation on arbitrarily-shaped geometries
void buildSquare2D(World& world, const int n_elems_root) {
    const int n_elems = n_elems_root * n_elems_root;
    world.grid_n = n_elems_root;
    
    // Initialize materials
    world.materials.emplace_back(Material{0.8, 0.0});    // Default material
    world.materials.emplace_back(Material{0.8, 0.5});    // Inflow material
    world.materials.emplace_back(Material{0.8, -0.5});   // Outflow material
    
    // Allocate elements
    world.elements_static.resize(n_elems);
    world.elements_dynamic.resize(n_elems);
    world.elements_dynamic_swap.resize(n_elems);
    
    // Initialize all elements with default material and zero energy
    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < static_cast<long long>(n_elems); ++i) {
        world.elements_static[i].material_idx = DEFAULT_MAT_ID;
        world.elements_static[i].num_connections = 0;
        world.elements_dynamic[i].current_energy = 0.0;
        world.elements_dynamic[i].total_flux = 0.0;
    }
    
    // Build connectivity: each element connects to its neighbors in 2D grid
    #pragma omp parallel for schedule(static)
    for (int x = 0; x < n_elems_root; ++x) {
        for (int y = 0; y < n_elems_root; ++y) {
            const int idx = x * n_elems_root + y;
            ElementStatic& elem = world.elements_static[idx];
            
            // Connect to neighbors (up, down, left, right)
            const int offsets[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
            
            for (int n = 0; n < 4; ++n) {
                const int nx = x + offsets[n][0];
                const int ny = y + offsets[n][1];
                
                // Check if neighbor is within bounds
                if (nx >= 0 && nx < n_elems_root && ny >= 0 && ny < n_elems_root) {
                    const int neighbor_idx = nx * n_elems_root + ny;
                    elem.connected_idx[elem.num_connections] = neighbor_idx;
                    elem.connected_flux[elem.num_connections] = 1.0;
                    elem.num_connections++;
                }
            }
        }
    }
    
    // Set corner elements as inflow/outflow to create interesting dynamics
    const int last = n_elems_root - 1;
    world.elements_static[0 * n_elems_root + 0].material_idx = INFLOW_MAT_ID;
    world.elements_static[0 * n_elems_root + last].material_idx = OUTFLOW_MAT_ID;
    world.elements_static[last * n_elems_root + 0].material_idx = OUTFLOW_MAT_ID;
    world.elements_static[last * n_elems_root + last].material_idx = INFLOW_MAT_ID;
}

// Compute energy flux between two elements
inline val_t computeFlux(const Material& mat, const ElementDynamic& this_elem,
                        val_t connection_flux, const ElementDynamic& other_elem) {
    return (other_elem.current_energy - this_elem.current_energy) * 
           mat.transfer_coeff * connection_flux * 0.25;
}

// CUDA kernel computing one Jacobi iteration over the local owned elements.
// Extended layout: ghost row above, local_rows owned rows, ghost row below.
// Host index li maps to extended index li + row_offset.
__global__ void fluxKernelImpl(
    size_t local_n,
    const double* __restrict__ cur_energy,
    double* __restrict__ next_energy,
    const double* __restrict__ cur_flux,
    double* __restrict__ next_flux,
    const uint64_t* __restrict__ offsets,
    const uint32_t* __restrict__ mat_idx,
    const Material* __restrict__ materials,
    const uint32_t* __restrict__ conn_idx,
    const double* __restrict__ conn_flux,
    size_t row_offset)
{
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t li = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         li < local_n; li += stride) {
        const size_t ext_i = li + row_offset;
        const double self_energy = cur_energy[ext_i];
        const Material mat = materials[mat_idx[li]];
        const double tc = mat.transfer_coeff;
        const uint64_t begin = offsets[li];
        const uint64_t end = offsets[li + 1];
        double total = mat.external_flow;
        for (uint64_t k = begin; k < end; ++k) {
            const double other_energy = cur_energy[conn_idx[k]];
            double q = __dmul_rn(__dsub_rn(other_energy, self_energy), tc);
            q = __dmul_rn(q, conn_flux[k]);
            if ((k + 1 == end) && (((end - begin) & 1ULL) != 0ULL)) {
                total = __fma_rn(q, 0.25, total);
            } else {
                total = __dadd_rn(total, __dmul_rn(q, 0.25));
            }
        }
        next_energy[ext_i] = __dadd_rn(self_energy, total);
        next_flux[ext_i] = __dadd_rn(cur_flux[ext_i], fabs(total));
    }
}

static void checkCuda(cudaError_t err) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

// Run simulation for n_iters iterations using MPI domain decomposition
// (one rank per GPU/island), OpenMP for host parallelism, and CUDA kernels.
long long runSimulation(World& world, const int n_iters) {
    const int n_elems_root = world.grid_n;
    if (n_elems_root <= 0) return 0;

    int rank = 0;
    int nprocs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    const int n = n_elems_root;
    const int rows_per = n / nprocs;
    const int rem = n % nprocs;
    const int row_start = rank * rows_per + std::min(rank, rem);
    const int local_rows = rows_per + (rank < rem ? 1 : 0);
    const int row_end = row_start + local_rows;
    const size_t local_n = static_cast<size_t>(local_rows) * static_cast<size_t>(n);
    const size_t ext_n = static_cast<size_t>(local_rows + 2) * static_cast<size_t>(n);
    const bool active = local_rows > 0;
    const int active_count = (n < nprocs) ? n : nprocs;

    double* d_cur = nullptr;
    double* d_next = nullptr;
    double* d_flux_cur = nullptr;
    double* d_flux_next = nullptr;
    uint64_t* d_offsets = nullptr;
    uint32_t* d_mat_idx = nullptr;
    Material* d_materials = nullptr;
    uint32_t* d_conn_idx = nullptr;
    double* d_conn_flux = nullptr;

    std::vector<double> local_energy;
    std::vector<double> local_flux;

    if (active) {
        int dev_count = 0;
        cudaError_t dev_err = cudaGetDeviceCount(&dev_count);
        if (dev_err != cudaSuccess || dev_count <= 0) {
            fprintf(stderr, "CUDA error: no CUDA device available: %s\n",
                    cudaGetErrorString(dev_err));
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        checkCuda(cudaSetDevice(rank % dev_count));

        std::vector<uint64_t> h_offsets(local_n + 1, 0);
        std::vector<uint32_t> h_mat_idx(local_n, 0);
        std::vector<double> h_energy_ext(ext_n, 0.0);
        std::vector<double> h_flux_ext(ext_n, 0.0);

        #pragma omp parallel for schedule(static)
        for (long long ii = 0; ii < static_cast<long long>(local_n); ++ii) {
            const int lx = static_cast<int>(ii / n);
            const int y = static_cast<int>(ii % n);
            const int gx = row_start + lx;
            const idx_t g = static_cast<idx_t>(gx) * n + y;
            const ElementStatic& es = world.elements_static[g];
            const size_t li = static_cast<size_t>(ii);
            h_offsets[li + 1] = es.num_connections;
            h_mat_idx[li] = static_cast<uint32_t>(es.material_idx);
            const size_t ext_i = li + static_cast<size_t>(n);
            h_energy_ext[ext_i] = world.elements_dynamic[g].current_energy;
            h_flux_ext[ext_i] = world.elements_dynamic[g].total_flux;
        }
        for (size_t li = 0; li < local_n; ++li) {
            h_offsets[li + 1] += h_offsets[li];
        }
        const uint64_t total_conn = h_offsets[local_n];
        std::unique_ptr<uint32_t[]> h_conn_idx(new uint32_t[total_conn > 0 ? total_conn : 1]);
        std::unique_ptr<double[]> h_conn_flux(new double[total_conn > 0 ? total_conn : 1]);

        #pragma omp parallel for schedule(static)
        for (long long ii = 0; ii < static_cast<long long>(local_n); ++ii) {
            const int lx = static_cast<int>(ii / n);
            const int y = static_cast<int>(ii % n);
            const int gx = row_start + lx;
            const idx_t g = static_cast<idx_t>(gx) * n + y;
            const ElementStatic& es = world.elements_static[g];
            const size_t li = static_cast<size_t>(ii);
            uint64_t k = h_offsets[li];
            const uint32_t nc = static_cast<uint32_t>(es.num_connections);
            for (uint32_t j = 0; j < nc; ++j, ++k) {
                const idx_t ng = es.connected_idx[j];
                const int nx = static_cast<int>(ng / n);
                const int ny = static_cast<int>(ng % n);
                size_t neigh_ext;
                if (nx == row_start - 1) {
                    neigh_ext = static_cast<size_t>(ny);
                } else if (nx == row_end) {
                    neigh_ext = static_cast<size_t>(local_rows + 1) * n + ny;
                } else {
                    const int rel = nx - row_start + 1;
                    neigh_ext = static_cast<size_t>(rel) * n + ny;
                }
                h_conn_idx[k] = static_cast<uint32_t>(neigh_ext);
                h_conn_flux[k] = es.connected_flux[j];
            }
        }
        std::vector<Material> h_materials = world.materials;

        checkCuda(cudaMalloc(&d_cur, ext_n * sizeof(double)));
        checkCuda(cudaMalloc(&d_next, ext_n * sizeof(double)));
        checkCuda(cudaMalloc(&d_flux_cur, ext_n * sizeof(double)));
        checkCuda(cudaMalloc(&d_flux_next, ext_n * sizeof(double)));
        checkCuda(cudaMalloc(&d_offsets, (local_n + 1) * sizeof(uint64_t)));
        checkCuda(cudaMalloc(&d_mat_idx, local_n * sizeof(uint32_t)));
        checkCuda(cudaMalloc(&d_materials, h_materials.size() * sizeof(Material)));
        checkCuda(cudaMalloc(&d_conn_idx, (total_conn > 0 ? total_conn : 1) * sizeof(uint32_t)));
        checkCuda(cudaMalloc(&d_conn_flux, (total_conn > 0 ? total_conn : 1) * sizeof(double)));

        checkCuda(cudaMemcpy(d_cur, h_energy_ext.data(), ext_n * sizeof(double), cudaMemcpyHostToDevice));
        checkCuda(cudaMemcpy(d_flux_cur, h_flux_ext.data(), ext_n * sizeof(double), cudaMemcpyHostToDevice));
        checkCuda(cudaMemcpy(d_offsets, h_offsets.data(), (local_n + 1) * sizeof(uint64_t), cudaMemcpyHostToDevice));
        checkCuda(cudaMemcpy(d_mat_idx, h_mat_idx.data(), local_n * sizeof(uint32_t), cudaMemcpyHostToDevice));
        checkCuda(cudaMemcpy(d_materials, h_materials.data(), h_materials.size() * sizeof(Material), cudaMemcpyHostToDevice));
        if (total_conn > 0) {
            checkCuda(cudaMemcpy(d_conn_idx, h_conn_idx.get(), total_conn * sizeof(uint32_t), cudaMemcpyHostToDevice));
            checkCuda(cudaMemcpy(d_conn_flux, h_conn_flux.get(), total_conn * sizeof(double), cudaMemcpyHostToDevice));
        }
    }

    const size_t row_bytes = static_cast<size_t>(n) * sizeof(double);
    const size_t row_offset = static_cast<size_t>(n);
    const dim3 block(256, 1, 1);
    double* h_send_first = nullptr;
    double* h_send_last = nullptr;
    double* h_recv_top = nullptr;
    double* h_recv_bottom = nullptr;
    if (active) {
        checkCuda(cudaHostAlloc(&h_send_first, row_bytes, cudaHostAllocDefault));
        checkCuda(cudaHostAlloc(&h_send_last, row_bytes, cudaHostAllocDefault));
        checkCuda(cudaHostAlloc(&h_recv_top, row_bytes, cudaHostAllocDefault));
        checkCuda(cudaHostAlloc(&h_recv_bottom, row_bytes, cudaHostAllocDefault));
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    for (int iter = 0; iter < n_iters; ++iter) {
        if (active && active_count > 1) {
            const bool has_prev = (rank > 0);
            const bool has_next = (rank < active_count - 1);
            if (has_prev) {
                checkCuda(cudaMemcpyAsync(h_send_first, d_cur + row_offset,
                                          row_bytes, cudaMemcpyDeviceToHost, 0));
            }
            if (has_next) {
                checkCuda(cudaMemcpyAsync(h_send_last,
                                          d_cur + static_cast<size_t>(local_rows) * n,
                                          row_bytes, cudaMemcpyDeviceToHost, 0));
            }
            checkCuda(cudaStreamSynchronize(0));
            const int prev = has_prev ? rank - 1 : MPI_PROC_NULL;
            const int next = has_next ? rank + 1 : MPI_PROC_NULL;
            MPI_Sendrecv(h_send_first, n, MPI_DOUBLE, prev, 10,
                         h_recv_bottom, n, MPI_DOUBLE, next, 10,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Sendrecv(h_send_last, n, MPI_DOUBLE, next, 11,
                         h_recv_top, n, MPI_DOUBLE, prev, 11,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            if (has_prev) {
                checkCuda(cudaMemcpyAsync(d_cur, h_recv_top, row_bytes,
                                          cudaMemcpyHostToDevice, 0));
            }
            if (has_next) {
                checkCuda(cudaMemcpyAsync(d_cur + static_cast<size_t>(local_rows + 1) * n,
                                          h_recv_bottom, row_bytes,
                                          cudaMemcpyHostToDevice, 0));
            }
        }

        if (active) {
            const unsigned int grid_x =
                static_cast<unsigned int>((local_n + block.x - 1) / block.x);
            fluxKernelImpl<<<grid_x, block>>>(
                local_n, d_cur, d_next, d_flux_cur, d_flux_next,
                d_offsets, d_mat_idx, d_materials, d_conn_idx, d_conn_flux, row_offset);
            checkCuda(cudaGetLastError());
            std::swap(d_cur, d_next);
            std::swap(d_flux_cur, d_flux_next);
        }
    }

    if (active) checkCuda(cudaDeviceSynchronize());
    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    long long duration_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    MPI_Allreduce(MPI_IN_PLACE, &duration_ms, 1, MPI_LONG_LONG_INT,
                  MPI_MAX, MPI_COMM_WORLD);

    if (active) {
        local_energy.resize(local_n);
        local_flux.resize(local_n);
        checkCuda(cudaMemcpy(local_energy.data(), d_cur + row_offset,
                             local_n * sizeof(double), cudaMemcpyDeviceToHost));
        checkCuda(cudaMemcpy(local_flux.data(), d_flux_cur + row_offset,
                             local_n * sizeof(double), cudaMemcpyDeviceToHost));
    }

    if (active) {
        checkCuda(cudaFreeHost(h_send_first));
        checkCuda(cudaFreeHost(h_send_last));
        checkCuda(cudaFreeHost(h_recv_top));
        checkCuda(cudaFreeHost(h_recv_bottom));
    }

    std::vector<int> counts(nprocs, 0);
    std::vector<int> displs(nprocs, 0);
    for (int r = 0; r < nprocs; ++r) {
        const int rows_r = rows_per + (r < rem ? 1 : 0);
        const int start_r = r * rows_per + std::min(r, rem);
        counts[r] = rows_r * n;
        displs[r] = start_r * n;
    }

    std::vector<double> all_energy;
    std::vector<double> all_flux;
    if (rank == 0) {
        all_energy.resize(static_cast<size_t>(n) * n);
        all_flux.resize(static_cast<size_t>(n) * n);
    }
    MPI_Gatherv(local_energy.data(), static_cast<int>(local_n), MPI_DOUBLE,
                rank == 0 ? all_energy.data() : nullptr, counts.data(), displs.data(),
                MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gatherv(local_flux.data(), static_cast<int>(local_n), MPI_DOUBLE,
                rank == 0 ? all_flux.data() : nullptr, counts.data(), displs.data(),
                MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        const size_t total_n = static_cast<size_t>(n) * static_cast<size_t>(n);
        #pragma omp parallel for schedule(static)
        for (long long i = 0; i < static_cast<long long>(total_n); ++i) {
            world.elements_dynamic[i].current_energy = all_energy[i];
            world.elements_dynamic[i].total_flux = all_flux[i];
        }
    }

    if (active) {
        checkCuda(cudaFree(d_cur));
        checkCuda(cudaFree(d_next));
        checkCuda(cudaFree(d_flux_cur));
        checkCuda(cudaFree(d_flux_next));
        checkCuda(cudaFree(d_offsets));
        checkCuda(cudaFree(d_mat_idx));
        checkCuda(cudaFree(d_materials));
        checkCuda(cudaFree(d_conn_idx));
        checkCuda(cudaFree(d_conn_flux));
    }
    return duration_ms;
}

// Validate simulation results
bool validateResults(const World& world) {
    val_t energy_sum = 0.0;
    val_t flux_sum = 0.0;
    val_t energy_max = std::numeric_limits<val_t>::lowest();
    val_t energy_min = std::numeric_limits<val_t>::max();
    
    for (const auto& elem : world.elements_dynamic) {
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
    for (size_t i = 0; i < elements.size(); ++i) {
        // Simple hash combining energy and flux values
        const uint64_t* e_ptr = reinterpret_cast<const uint64_t*>(&elements[i].current_energy);
        const uint64_t* f_ptr = reinterpret_cast<const uint64_t*>(&elements[i].total_flux);
        hash ^= (*e_ptr + i) * 0x9e3779b97f4a7c15ULL;
        hash ^= (*f_ptr + i) * 0xbf58476d1ce4e5b9ULL;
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
    int mpi_rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);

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
            if (mpi_rank == 0) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (mpi_rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }
    
    const int n_elems = n_elems_root * n_elems_root;
    
    if (mpi_rank == 0) {
        printf("Unstructured Mesh Energy Transfer Benchmark\n");
        printf("============================================\n");
        printf("Grid size: %d x %d = %d elements\n", n_elems_root, n_elems_root, n_elems);
        printf("Iterations: %d\n", n_iters);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("\n");
    }
    
    // Build the unstructured mesh
    World world;
    buildSquare2D(world, n_elems_root);

    if (mpi_rank == 0) {
        printf("Building unstructured mesh...\n");
        // Calculate memory usage
        const size_t static_mem = world.elements_static.size() * sizeof(ElementStatic);
        const size_t dynamic_mem = world.elements_dynamic.size() * sizeof(ElementDynamic) * 2;
        const size_t total_mem = static_mem + dynamic_mem;
        printf("Memory usage: %.2f MB (static: %.2f MB, dynamic: %.2f MB)\n",
               total_mem / (1024.0 * 1024.0),
               static_mem / (1024.0 * 1024.0),
               dynamic_mem / (1024.0 * 1024.0));
        printf("\n");
        printf("Running simulation...\n");
    }
    
    // Run simulation
    const long long duration_ms = runSimulation(world, n_iters);
    
    int exit_code = 0;
    if (mpi_rank == 0) {
        printf("Computation time: %lld ms\n", duration_ms);
        
        // Calculate performance metrics
        const int n_measured_iters = std::max(n_iters - 1, 1);
        const double time_per_iter = static_cast<double>(duration_ms) / n_measured_iters;
        const double giga_elems_per_sec = (n_measured_iters * n_elems) / (duration_ms / 1000.0) / 1e9;
        
        // Approximate FLOPS: ~22 FLOPS per element per iteration (from reference)
        const double gflops = giga_elems_per_sec * 22.0;
        
        printf("Performance:\n");
        printf("  Time per iteration: %.4f ms\n", time_per_iter);
        printf("  Elements/sec: %.4f GigaElements/s\n", giga_elems_per_sec);
        printf("  Performance: %.4f GFLOPS\n", gflops);
        
        // Compute hash for verification
        const uint64_t hash = computeHash(world.elements_dynamic);
        printf("  Result hash: %016lX\n", hash);
        printf("\n");
        
        // Print results for external validation
        if (printResults) {
            std::vector<double> energyData;
            energyData.reserve(world.elements_dynamic.size());
            for (const auto& elem : world.elements_dynamic) {
                energyData.push_back(elem.current_energy);
            }
            print_results(energyData, "ElementEnergy");
        }
        
        // Validation
        if (validate) {
            bool valid = validateResults(world);
            if (!valid) {
                exit_code = 1;
            }
        }
    }
    
    MPI_Finalize();
    return exit_code;
}
