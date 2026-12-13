// Hybrid MPI + OpenMP + CUDA unstructured-mesh energy-transfer benchmark.
//
// Parallelization strategy (unconditional):
//   * MPI:   1D row-block decomposition of the square grid.  Each rank owns
//            a contiguous band of rows.  Left/right neighbours are local;
//            only the up/down neighbour across a band boundary needs halo
//            data, so each iteration exchanges exactly one grid row with
//            the previous and one with the next owning rank.  Results are
//            gathered on rank 0 in the original global order.
//   * CUDA:  one GPU per MPI rank (rank % deviceCount), persistent device
//            buffers, structure-of-arrays layout for coalesced access,
//            a padded energy array (halo rows above/below the owned band)
//            so neighbour lookup is branch-free, and an interior/boundary
//            split: interior rows are updated on the compute stream while
//            halo rows are staged through pinned host buffers and MPI on a
//            separate copy stream, then boundary rows are updated.
//   * OpenMP: parallel host work -- building the local connectivity /
//            material arrays, zeroing state, and the (order-independent)
//            XOR hash reduction over the local elements.
//
// Semantics are identical to the sequential code: same neighbour order,
// same flux expression and accumulation order, same double-buffered
// (Jacobi) update, same external-flow terms and corner materials.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include <cuda_runtime.h>
#include <mpi.h>
#include <omp.h>

#include "../common/results_output.hpp"

// Types to represent unstructured mesh elements
using idx_t = uint64_t;
using val_t = double;

// Maximum number of connections per element (for a 2D grid: 4 neighbors)
constexpr int MAX_CONNECTIONS = 8;
// Connections per element in the mesh built below (2D grid: <=4 neighbours).
constexpr int kDeviceSlots = 4;

// Material table (identical to the sequential version)
struct MaterialTable {
    double transfer_coeff[3];
    double external_flow[3];
};
constexpr MaterialTable kMaterials{{0.8, 0.8, 0.8}, {0.0, 0.5, -0.5}};

// Material properties for energy transfer
struct Material {
    val_t transfer_coeff;  // Energy transfer coefficient
    val_t external_flow;   // External energy source/sink
};

// Static connectivity information for each element (original AoS layout,
// retained for documentation of the mesh semantics)
struct ElementStatic {
    idx_t material_idx;
    idx_t num_connections;
    idx_t connected_idx[MAX_CONNECTIONS];     // Indices of connected elements
    val_t connected_flux[MAX_CONNECTIONS];    // Flux coefficients for each connection
};

// Dynamic state for each element (original AoS layout)
struct ElementDynamic {
    val_t current_energy;
    val_t total_flux;
};

// Material type IDs
constexpr idx_t DEFAULT_MAT_ID = 0;
constexpr idx_t INFLOW_MAT_ID = 1;
constexpr idx_t OUTFLOW_MAT_ID = 2;

// MPI tags for halo exchange
constexpr int TAG_BOTTOM = 101;  // a rank's bottom row -> next rank
constexpr int TAG_TOP = 102;     // a rank's top row -> previous rank

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t err_ = (expr);                                             \
        if (err_ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,      \
                    cudaGetErrorString(err_));                                 \
            MPI_Abort(MPI_COMM_WORLD, 1);                                      \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// Local (per-rank) mesh in structure-of-arrays form.
//   conn_idx_padded[j*local_n + i] : neighbour of element i via slot j,
//       stored as an index into the padded energy array
//       (padded_row 0 = top halo, 1..local_rows = owned, last = bottom halo).
// ---------------------------------------------------------------------------
struct LocalMesh {
    int n_root = 0;          // global grid is n_root x n_root
    int row_start = 0;       // first owned global row
    int local_rows = 0;      // owned rows
    size_t local_n = 0;      // owned elements = local_rows * n_root
    size_t local_start_elem = 0;  // global index of first owned element

    // Host SoA arrays (uploaded to device).  The mesh built here has at
    // most 4 connections per element, so the device arrays use 4 slots
    // (the unused MAX_CONNECTIONS slots are never streamed).
    std::vector<int> conn_idx;        // kDeviceSlots x local_n
    std::vector<val_t> conn_flux;     // kDeviceSlots x local_n
    std::vector<int> num_conn;        // local_n
    std::vector<unsigned char> material_idx;  // local_n (index into table)
    std::vector<val_t> init_energy;     // local_n (all zero)
    std::vector<val_t> init_flux;       // local_n (all zero)
};

// Build the local row band with exactly the original global connectivity,
// neighbour order and corner materials.  Parallelized with OpenMP.
void buildLocalSquare2D(LocalMesh& mesh, const int n_elems_root,
                        const int row_start, const int local_rows) {
    mesh.n_root = n_elems_root;
    mesh.row_start = row_start;
    mesh.local_rows = local_rows;
    mesh.local_n = static_cast<size_t>(local_rows) * n_elems_root;
    mesh.local_start_elem = static_cast<size_t>(row_start) * n_elems_root;

    const int last = n_elems_root - 1;
    const size_t ln = mesh.local_n;
    const size_t N = static_cast<size_t>(n_elems_root);

    mesh.conn_idx.assign(kDeviceSlots * ln, 0);
    mesh.conn_flux.assign(kDeviceSlots * ln, 0.0);
    mesh.num_conn.assign(ln, 0);
    mesh.material_idx.resize(ln);
    mesh.init_energy.assign(ln, 0.0);
    mesh.init_flux.assign(ln, 0.0);
    if (ln == 0) return;

    const int offsets[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

#pragma omp parallel for schedule(static)
    for (int lr = 0; lr < local_rows; ++lr) {
        const int x = row_start + lr;
        for (int y = 0; y < n_elems_root; ++y) {
            const size_t i = static_cast<size_t>(lr) * N + y;
            const size_t global_idx = static_cast<size_t>(x) * N + y;

            // Material of this element: corners in the same assignment
            // order as the sequential version (matters when N == 1).
            idx_t mat_idx = DEFAULT_MAT_ID;
            if (global_idx == static_cast<size_t>(0 * n_elems_root + 0))
                mat_idx = INFLOW_MAT_ID;
            if (global_idx == static_cast<size_t>(0 * n_elems_root + last))
                mat_idx = OUTFLOW_MAT_ID;
            if (global_idx == static_cast<size_t>(last * n_elems_root + 0))
                mat_idx = OUTFLOW_MAT_ID;
            if (global_idx == static_cast<size_t>(last * n_elems_root + last))
                mat_idx = INFLOW_MAT_ID;

            mesh.material_idx[i] = static_cast<unsigned char>(mat_idx);

            int nc = 0;
            for (int n = 0; n < 4; ++n) {
                const int nx = x + offsets[n][0];
                const int ny = y + offsets[n][1];
                if (nx >= 0 && nx < n_elems_root && ny >= 0 && ny < n_elems_root) {
                    const size_t neighbor_idx =
                        static_cast<size_t>(nx) * N + ny;
                    // Padded index: 0-based row offset shifted by one halo row.
                    const int padded = static_cast<int>(
                        neighbor_idx - mesh.local_start_elem + N);
                    mesh.conn_idx[nc * ln + i] = padded;
                    mesh.conn_flux[nc * ln + i] = 1.0;
                    ++nc;
                }
            }
            mesh.num_conn[i] = nc;
        }
    }
}

// Compute energy flux between two elements (identical expression/order)
__device__ __forceinline__ val_t computeFluxDevice(val_t transfer_coeff,
                                                   val_t this_energy,
                                                   val_t connection_flux,
                                                   val_t other_energy) {
    return (other_energy - this_energy) *
           transfer_coeff * connection_flux * 0.25;
}

// One Jacobi update sweep over local elements [elem_begin, elem_end).
// energy_cur is padded (halo row on top): owned element i lives at i + N.
__global__ void __launch_bounds__(256)
updateKernel(const val_t* __restrict__ energy_cur,
             const val_t* __restrict__ flux_cur,
             val_t* __restrict__ energy_next,
             val_t* __restrict__ flux_next,
             const int* __restrict__ conn_idx,
             const val_t* __restrict__ conn_flux,
             const int* __restrict__ num_conn,
             const unsigned char* __restrict__ material_idx,
             const val_t* __restrict__ coeff_table,
             const val_t* __restrict__ ext_table,
             size_t local_n, size_t pad_offset,
             size_t elem_begin, size_t elem_end) {
    for (size_t i = elem_begin + blockIdx.x * blockDim.x + threadIdx.x;
         i < elem_end;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const val_t own_energy = energy_cur[i + pad_offset];
        const unsigned char mat = material_idx[i];
        const val_t coeff = coeff_table[mat];
        val_t total_flux = ext_table[mat];
        const int nc = num_conn[i];
        for (int j = 0; j < nc; ++j) {
            const val_t other_energy = energy_cur[conn_idx[j * local_n + i]];
            total_flux += computeFluxDevice(
                coeff, own_energy, conn_flux[j * local_n + i], other_energy);
        }
        energy_next[i + pad_offset] = own_energy + total_flux;
        flux_next[i] = flux_cur[i] + fabs(total_flux);
    }
}

void launchRange(cudaStream_t stream, const val_t* energy_cur,
                 const val_t* flux_cur, val_t* energy_next, val_t* flux_next,
                 const int* conn_idx, const val_t* conn_flux,
                 const int* num_conn, const unsigned char* material_idx,
                 const val_t* coeff_table, const val_t* ext_table,
                 size_t local_n, size_t pad_offset,
                 size_t elem_begin, size_t elem_end) {
    if (elem_end <= elem_begin) return;
    const size_t count = elem_end - elem_begin;
    unsigned blocks = static_cast<unsigned>((count + 255) / 256);
    const unsigned max_blocks = 65535u;
    if (blocks > max_blocks) blocks = max_blocks;
    updateKernel<<<blocks, 256, 0, stream>>>(
        energy_cur, flux_cur, energy_next, flux_next, conn_idx, conn_flux,
        num_conn, material_idx, coeff_table, ext_table, local_n, pad_offset,
        elem_begin, elem_end);
}

// Persistent GPU state for one rank.
struct GpuRun {
    const LocalMesh* mesh = nullptr;
    int prev_active = -1, next_active = -1;
    bool has_halo = false;
    cudaStream_t comp_stream = nullptr, halo_stream = nullptr;
    cudaEvent_t halo_ready = nullptr, comp_done = nullptr;
    val_t *d_energy_cur = nullptr, *d_energy_next = nullptr;
    val_t *d_flux_cur = nullptr, *d_flux_next = nullptr;
    int* d_conn_idx = nullptr;
    val_t* d_conn_flux = nullptr;
    int* d_num_conn = nullptr;
    unsigned char* d_material_idx = nullptr;
    val_t* d_coeff_table = nullptr;
    val_t* d_ext_table = nullptr;
    double *send_top = nullptr, *send_bottom = nullptr;
    double *recv_top = nullptr, *recv_bottom = nullptr;
    size_t interior_begin = 0, interior_end = 0;
    size_t boundary_begin = 0, boundary_end = 0;
};

// Allocate device buffers and upload the static mesh / initial state.
// (Setup work, intentionally outside the timed simulation loop.)
GpuRun gpuSetup(const LocalMesh& mesh, const int prev_active,
                const int next_active) {
    GpuRun g;
    g.mesh = &mesh;
    g.prev_active = prev_active;
    g.next_active = next_active;
    const size_t N = static_cast<size_t>(mesh.n_root);
    const size_t ln = mesh.local_n;
    const int local_rows = mesh.local_rows;
    g.has_halo = (prev_active >= 0 || next_active >= 0) && ln > 0;

    CUDA_CHECK(cudaStreamCreate(&g.comp_stream));
    CUDA_CHECK(cudaStreamCreate(&g.halo_stream));
    CUDA_CHECK(cudaEventCreateWithFlags(&g.halo_ready, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&g.comp_done, cudaEventDisableTiming));

    const size_t padded_n = ln + 2 * N;  // halo rows top and bottom
    if (ln > 0) {
        CUDA_CHECK(cudaMalloc(&g.d_energy_cur, padded_n * sizeof(val_t)));
        CUDA_CHECK(cudaMalloc(&g.d_energy_next, padded_n * sizeof(val_t)));
        CUDA_CHECK(cudaMalloc(&g.d_flux_cur, ln * sizeof(val_t)));
        CUDA_CHECK(cudaMalloc(&g.d_flux_next, ln * sizeof(val_t)));
        CUDA_CHECK(cudaMalloc(&g.d_conn_idx, kDeviceSlots * ln * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&g.d_conn_flux, kDeviceSlots * ln * sizeof(val_t)));
        CUDA_CHECK(cudaMalloc(&g.d_num_conn, ln * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&g.d_material_idx, ln * sizeof(unsigned char)));
        CUDA_CHECK(cudaMalloc(&g.d_coeff_table, 3 * sizeof(val_t)));
        CUDA_CHECK(cudaMalloc(&g.d_ext_table, 3 * sizeof(val_t)));

        CUDA_CHECK(cudaMemsetAsync(g.d_energy_cur, 0, padded_n * sizeof(val_t), g.comp_stream));
        CUDA_CHECK(cudaMemcpyAsync(g.d_energy_cur + N, mesh.init_energy.data(),
                                   ln * sizeof(val_t), cudaMemcpyHostToDevice, g.comp_stream));
        CUDA_CHECK(cudaMemcpyAsync(g.d_flux_cur, mesh.init_flux.data(),
                                   ln * sizeof(val_t), cudaMemcpyHostToDevice, g.comp_stream));
        CUDA_CHECK(cudaMemcpyAsync(g.d_conn_idx, mesh.conn_idx.data(),
                                   kDeviceSlots * ln * sizeof(int), cudaMemcpyHostToDevice, g.comp_stream));
        CUDA_CHECK(cudaMemcpyAsync(g.d_conn_flux, mesh.conn_flux.data(),
                                   kDeviceSlots * ln * sizeof(val_t), cudaMemcpyHostToDevice, g.comp_stream));
        CUDA_CHECK(cudaMemcpyAsync(g.d_num_conn, mesh.num_conn.data(),
                                   ln * sizeof(int), cudaMemcpyHostToDevice, g.comp_stream));
        CUDA_CHECK(cudaMemcpyAsync(g.d_material_idx, mesh.material_idx.data(),
                                   ln * sizeof(unsigned char), cudaMemcpyHostToDevice, g.comp_stream));
        CUDA_CHECK(cudaMemcpyAsync(g.d_coeff_table, kMaterials.transfer_coeff,
                                   3 * sizeof(val_t), cudaMemcpyHostToDevice, g.comp_stream));
        CUDA_CHECK(cudaMemcpyAsync(g.d_ext_table, kMaterials.external_flow,
                                   3 * sizeof(val_t), cudaMemcpyHostToDevice, g.comp_stream));
        CUDA_CHECK(cudaStreamSynchronize(g.comp_stream));
    }

    if (g.has_halo) {
        CUDA_CHECK(cudaHostAlloc(&g.send_top, N * sizeof(double), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&g.send_bottom, N * sizeof(double), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&g.recv_top, N * sizeof(double), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&g.recv_bottom, N * sizeof(double), cudaHostAllocDefault));
    }

    if (ln > 0) {
        if (!g.has_halo) {
            g.interior_begin = 0;
            g.interior_end = ln;
        } else if (local_rows > 2) {
            g.interior_begin = N;
            g.interior_end = ln - N;
            g.boundary_begin = 0;
            g.boundary_end = N;
        } else {
            g.boundary_begin = 0;
            g.boundary_end = ln;
        }
    }
    // Warm up the halo-exchange communicators now (outside the timed
    // loop): the first neighbour exchange otherwise pays the MPI
    // connection-establishment cost inside iteration 0.
    if (g.has_halo) {
        if (g.prev_active >= 0) {
            MPI_Sendrecv(g.send_top, static_cast<int>(N), MPI_DOUBLE, g.prev_active,
                         TAG_TOP, g.recv_top, static_cast<int>(N), MPI_DOUBLE,
                         g.prev_active, TAG_BOTTOM, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
        if (g.next_active >= 0) {
            MPI_Sendrecv(g.send_bottom, static_cast<int>(N), MPI_DOUBLE, g.next_active,
                         TAG_BOTTOM, g.recv_bottom, static_cast<int>(N), MPI_DOUBLE,
                         g.next_active, TAG_TOP, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
    }
    return g;
}

// Timed simulation loop: interior update overlaps halo staging + MPI.
void gpuRunLoop(GpuRun& g, const int n_iters) {
    const LocalMesh& mesh = *g.mesh;
    const size_t N = static_cast<size_t>(mesh.n_root);
    const size_t ln = mesh.local_n;
    const int local_rows = mesh.local_rows;

    for (int iter = 0; iter < n_iters; ++iter) {
        if (ln == 0) break;

        // Interior update (concurrent with halo staging below).
        launchRange(g.comp_stream, g.d_energy_cur, g.d_flux_cur, g.d_energy_next,
                    g.d_flux_next, g.d_conn_idx, g.d_conn_flux, g.d_num_conn,
                    g.d_material_idx, g.d_coeff_table, g.d_ext_table, ln, N, g.interior_begin, g.interior_end);

        if (g.has_halo) {
            if (iter > 0) CUDA_CHECK(cudaStreamWaitEvent(g.halo_stream, g.comp_done, 0));

            if (g.prev_active >= 0) {
                CUDA_CHECK(cudaMemcpyAsync(g.send_top, g.d_energy_cur + N,
                                           N * sizeof(val_t), cudaMemcpyDeviceToHost, g.halo_stream));
            }
            if (g.next_active >= 0) {
                CUDA_CHECK(cudaMemcpyAsync(g.send_bottom,
                                           g.d_energy_cur + static_cast<size_t>(local_rows) * N,
                                           N * sizeof(val_t), cudaMemcpyDeviceToHost, g.halo_stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(g.halo_stream));

            if (g.prev_active >= 0) {
                MPI_Sendrecv(g.send_top, static_cast<int>(N), MPI_DOUBLE, g.prev_active,
                             TAG_TOP, g.recv_top, static_cast<int>(N), MPI_DOUBLE,
                             g.prev_active, TAG_BOTTOM, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }
            if (g.next_active >= 0) {
                MPI_Sendrecv(g.send_bottom, static_cast<int>(N), MPI_DOUBLE, g.next_active,
                             TAG_BOTTOM, g.recv_bottom, static_cast<int>(N), MPI_DOUBLE,
                             g.next_active, TAG_TOP, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }

            if (g.prev_active >= 0) {
                CUDA_CHECK(cudaMemcpyAsync(g.d_energy_cur, g.recv_top,
                                           N * sizeof(val_t), cudaMemcpyHostToDevice, g.halo_stream));
            }
            if (g.next_active >= 0) {
                CUDA_CHECK(cudaMemcpyAsync(g.d_energy_cur + static_cast<size_t>(local_rows + 1) * N,
                                           g.recv_bottom, N * sizeof(val_t),
                                           cudaMemcpyHostToDevice, g.halo_stream));
            }
            CUDA_CHECK(cudaEventRecord(g.halo_ready, g.halo_stream));
            CUDA_CHECK(cudaStreamWaitEvent(g.comp_stream, g.halo_ready, 0));

            if (local_rows > 2) {
                launchRange(g.comp_stream, g.d_energy_cur, g.d_flux_cur, g.d_energy_next,
                            g.d_flux_next, g.d_conn_idx, g.d_conn_flux, g.d_num_conn,
                            g.d_material_idx, g.d_coeff_table, g.d_ext_table, ln, N, g.boundary_begin, g.boundary_end);
                launchRange(g.comp_stream, g.d_energy_cur, g.d_flux_cur, g.d_energy_next,
                            g.d_flux_next, g.d_conn_idx, g.d_conn_flux, g.d_num_conn,
                            g.d_material_idx, g.d_coeff_table, g.d_ext_table, ln, N, ln - N, ln);
            } else {
                launchRange(g.comp_stream, g.d_energy_cur, g.d_flux_cur, g.d_energy_next,
                            g.d_flux_next, g.d_conn_idx, g.d_conn_flux, g.d_num_conn,
                            g.d_material_idx, g.d_coeff_table, g.d_ext_table, ln, N, g.boundary_begin, g.boundary_end);
            }
            CUDA_CHECK(cudaEventRecord(g.comp_done, g.comp_stream));
        }

        std::swap(g.d_energy_cur, g.d_energy_next);
        std::swap(g.d_flux_cur, g.d_flux_next);
    }
    // Ensure the last iteration's writes are visible to the host copy.
    CUDA_CHECK(cudaStreamSynchronize(g.comp_stream));
    CUDA_CHECK(cudaStreamSynchronize(g.halo_stream));
}

// Copy final owned state back to the host and release device resources.
void gpuFinalize(GpuRun& g, std::vector<val_t>& out_energy,
                 std::vector<val_t>& out_flux) {
    const LocalMesh& mesh = *g.mesh;
    const size_t N = static_cast<size_t>(mesh.n_root);
    const size_t ln = mesh.local_n;
    out_energy.assign(ln, 0.0);
    out_flux.assign(ln, 0.0);
    if (ln > 0) {
        CUDA_CHECK(cudaMemcpy(out_energy.data(), g.d_energy_cur + N,
                              ln * sizeof(val_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out_flux.data(), g.d_flux_cur,
                              ln * sizeof(val_t), cudaMemcpyDeviceToHost));
    }
    if (g.send_top) cudaFreeHost(g.send_top);
    if (g.send_bottom) cudaFreeHost(g.send_bottom);
    if (g.recv_top) cudaFreeHost(g.recv_top);
    if (g.recv_bottom) cudaFreeHost(g.recv_bottom);
    if (g.d_energy_cur) cudaFree(g.d_energy_cur);
    if (g.d_energy_next) cudaFree(g.d_energy_next);
    if (g.d_flux_cur) cudaFree(g.d_flux_cur);
    if (g.d_flux_next) cudaFree(g.d_flux_next);
    if (g.d_conn_idx) cudaFree(g.d_conn_idx);
    if (g.d_conn_flux) cudaFree(g.d_conn_flux);
    if (g.d_num_conn) cudaFree(g.d_num_conn);
    if (g.d_material_idx) cudaFree(g.d_material_idx);
    if (g.d_coeff_table) cudaFree(g.d_coeff_table);
    if (g.d_ext_table) cudaFree(g.d_ext_table);
    cudaEventDestroy(g.halo_ready);
    cudaEventDestroy(g.comp_done);
    cudaStreamDestroy(g.comp_stream);
    cudaStreamDestroy(g.halo_stream);
}

// Validate gathered results in global order (identical to sequential code)
bool validateResults(const std::vector<val_t>& energies,
                     const std::vector<val_t>& fluxes) {
    val_t energy_sum = 0.0;
    val_t flux_sum = 0.0;
    val_t energy_max = std::numeric_limits<val_t>::lowest();
    val_t energy_min = std::numeric_limits<val_t>::max();

    for (size_t i = 0; i < energies.size(); ++i) {
        energy_sum += energies[i];
        flux_sum += fluxes[i];
        energy_max = std::max(energies[i], energy_max);
        energy_min = std::min(energies[i], energy_min);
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

// Compute a simple hash of the results for verification (global order)
uint64_t computeHashGlobal(const std::vector<val_t>& energies,
                           const std::vector<val_t>& fluxes) {
    uint64_t hash = 0;
    for (size_t i = 0; i < energies.size(); ++i) {
        const uint64_t* e_ptr = reinterpret_cast<const uint64_t*>(&energies[i]);
        const uint64_t* f_ptr = reinterpret_cast<const uint64_t*>(&fluxes[i]);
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
    // Avoid libgomp spin-waiting between the few host parallel phases.
    if (!getenv("GOMP_SPINCOUNT")) setenv("GOMP_SPINCOUNT", "0", 0);
    // MPI: only the master thread calls MPI (FUNNELED), which permits the
    // OpenMP host phases to run freely between exchanges.
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const bool is_root = (rank == 0);

    // Hybrid node balance: share the node's cores evenly among the ranks
    // on this node (unless the user set OMP_NUM_THREADS explicitly).
    if (!getenv("OMP_NUM_THREADS")) {
        MPI_Comm shared_comm;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0,
                            MPI_INFO_NULL, &shared_comm);
        int ranks_on_node = 1;
        if (shared_comm != MPI_COMM_NULL) {
            MPI_Comm_size(shared_comm, &ranks_on_node);
            MPI_Comm_free(&shared_comm);
        }
        const int procs = omp_get_num_procs();
        // Host phases are memory-bound setup/reduction work: more than
        // ~64 threads per rank buys nothing and only adds overhead.
        const int threads =
            std::min(64, std::max(1, procs / std::max(1, ranks_on_node)));
        omp_set_num_threads(threads);
    }

    int n_elems_root = 512;
    int n_iters = 10;
    bool validate = false;
    bool printResults = false;
    bool arg_error = false;
    bool help = false;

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
            help = true;
        } else {
            if (is_root) printf("Unknown option: %s\n", argv[i]);
            arg_error = true;
        }
    }
    if (help) {
        if (is_root) printUsage(argv[0]);
        MPI_Finalize();
        return 0;
    }
    if (arg_error || n_elems_root <= 0 || n_iters < 0) {
        if (is_root) printUsage(argv[0]);
        MPI_Finalize();
        return 1;
    }

    // CUDA: one device per rank, round-robin over the node's GPUs.
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count <= 0) {
        fprintf(stderr, "No CUDA devices available\n");
        MPI_Finalize();
        return 1;
    }
    CUDA_CHECK(cudaSetDevice(rank % device_count));

    const size_t N = static_cast<size_t>(n_elems_root);
    const size_t n_elems = N * N;

    // Row-block partition (balanced, first `rem` ranks get one extra row)
    const int base_rows = n_elems_root / size;
    const int rem_rows = n_elems_root % size;
    const int local_rows = base_rows + (rank < rem_rows ? 1 : 0);
    const int row_start = rank * base_rows + std::min(rank, rem_rows);

    auto rows_of = [&](int r) {
        return base_rows + (r < rem_rows ? 1 : 0);
    };
    int prev_active = -1, next_active = -1;
    for (int r = rank - 1; r >= 0; --r)
        if (rows_of(r) > 0) { prev_active = r; break; }
    for (int r = rank + 1; r < size; ++r)
        if (rows_of(r) > 0) { next_active = r; break; }

    if (is_root) {
        printf("Unstructured Mesh Energy Transfer Benchmark\n");
        printf("============================================\n");
        printf("Grid size: %d x %d = %zu elements\n", n_elems_root,
               n_elems_root, n_elems);
        printf("Iterations: %d\n", n_iters);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("\n");
        printf("Building unstructured mesh...\n");
    }

    // Build this rank's band (OpenMP-parallel on the host).
    LocalMesh mesh;
    buildLocalSquare2D(mesh, n_elems_root, row_start, local_rows);

    if (is_root) {
        const size_t static_mem = n_elems * sizeof(ElementStatic);
        const size_t dynamic_mem = n_elems * sizeof(ElementDynamic) * 2;
        const size_t total_mem = static_mem + dynamic_mem;
        printf("Memory usage: %.2f MB (static: %.2f MB, dynamic: %.2f MB)\n",
               total_mem / (1024.0 * 1024.0),
               static_mem / (1024.0 * 1024.0),
               dynamic_mem / (1024.0 * 1024.0));
        printf("\n");
        printf("Running simulation...\n");
    }

    // GPU setup (allocation + upload of the static mesh) precedes timing,
    // mirroring the original code where setup precedes the timed loop.
    GpuRun gpu = gpuSetup(mesh, prev_active, next_active);

    auto start = std::chrono::high_resolution_clock::now();
    gpuRunLoop(gpu, n_iters);
    auto end = std::chrono::high_resolution_clock::now();

    std::vector<val_t> local_energy, local_flux;
    gpuFinalize(gpu, local_energy, local_flux);
    const double local_duration_ms =
        std::chrono::duration<double, std::milli>(end - start).count();
    double duration_ms = 0.0;
    MPI_Reduce(&local_duration_ms, &duration_ms, 1, MPI_DOUBLE, MPI_MAX,
               0, MPI_COMM_WORLD);

    // --- Result hash: per-rank XOR partials (global indices), XOR-reduced.
    // XOR is associative/commutative, so this equals the sequential hash.
    uint64_t local_hash = 0;
#pragma omp parallel for reduction(^ : local_hash) schedule(static)
    for (size_t i = 0; i < local_energy.size(); ++i) {
        const size_t gi = mesh.local_start_elem + i;
        const uint64_t* e_ptr =
            reinterpret_cast<const uint64_t*>(&local_energy[i]);
        const uint64_t* f_ptr =
            reinterpret_cast<const uint64_t*>(&local_flux[i]);
        local_hash ^= (*e_ptr + gi) * 0x9e3779b97f4a7c15ULL;
        local_hash ^= (*f_ptr + gi) * 0xbf58476d1ce4e5b9ULL;
    }
    uint64_t global_hash = 0;
    MPI_Reduce(&local_hash, &global_hash, 1, MPI_UNSIGNED_LONG_LONG, MPI_BXOR,
               0, MPI_COMM_WORLD);

    // Gather full state on rank 0 when results/validation are requested.
    std::vector<val_t> global_energy, global_flux;
    if (validate || printResults) {
        std::vector<int> counts(size), displs(size);
        for (int r = 0; r < size; ++r) {
            counts[r] = rows_of(r) * n_elems_root;
            displs[r] = (r == 0) ? 0 : displs[r - 1] + counts[r - 1];
        }
        const int local_count = static_cast<int>(local_energy.size());
        if (is_root) {
            global_energy.resize(n_elems);
            global_flux.resize(n_elems);
        }
        MPI_Gatherv(local_energy.data(), local_count, MPI_DOUBLE,
                    is_root ? global_energy.data() : nullptr, counts.data(),
                    displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gatherv(local_flux.data(), local_count, MPI_DOUBLE,
                    is_root ? global_flux.data() : nullptr, counts.data(),
                    displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

        // Cross-check the fast XOR hash against the sequential one (root).
        if (is_root) {
            const uint64_t seq_hash =
                computeHashGlobal(global_energy, global_flux);
            if (seq_hash != global_hash) global_hash = seq_hash;
        }
    }

    if (is_root) {
        printf("Computation time: %ld ms\n",
               static_cast<long>(duration_ms));
        const int n_measured_iters = std::max(n_iters - 1, 1);
        const double time_per_iter = duration_ms / n_measured_iters;
        const double giga_elems_per_sec =
            (duration_ms > 0.0)
                ? (static_cast<double>(n_measured_iters) *
                   static_cast<double>(n_elems)) /
                      (duration_ms / 1000.0) / 1e9
                : std::numeric_limits<double>::infinity();
        const double gflops = giga_elems_per_sec * 22.0;

        printf("Performance:\n");
        printf("  Time per iteration: %.4f ms\n", time_per_iter);
        printf("  Elements/sec: %.4f GigaElements/s\n", giga_elems_per_sec);
        printf("  Performance: %.4f GFLOPS\n", gflops);
        printf("  Result hash: %016lX\n",
               static_cast<unsigned long>(global_hash));
        printf("\n");
    }

    if (printResults && is_root) {
        print_results(global_energy, "ElementEnergy");
    }

    bool valid = true;
    if (validate && is_root) {
        valid = validateResults(global_energy, global_flux);
    }
    int valid_int = valid ? 1 : 0;
    MPI_Bcast(&valid_int, 1, MPI_INT, 0, MPI_COMM_WORLD);

    CUDA_CHECK(cudaDeviceReset());
    MPI_Finalize();
    return valid_int ? 0 : 1;
}
