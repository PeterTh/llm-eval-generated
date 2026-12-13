// Hybrid MPI + OpenMP + CUDA unstructured mesh energy-transfer benchmark.
//
// Parallel strategy (used unconditionally):
//   * MPI: one-dimensional domain decomposition over mesh rows.  Every rank
//     owns a contiguous band of rows, exchanges one halo row with each
//     neighbour rank per iteration (non-blocking sends/receives), and
//     participates in global reductions / gathers for the result hash and
//     for validation output.
//   * CUDA: the time-stepping update runs as one thread per element on the
//     GPU bound to this rank (the node-local MPI rank selects the device).
//     Energies are kept resident on the device in double buffers; only the
//     two boundary rows cross the PCIe bus each iteration (via pinned host
//     staging buffers) for the MPI halo exchange.
//   * OpenMP: mesh construction, the AoS->SoA conversion feeding the GPU,
//     and the final assembly of global results on the host are parallelised
//     across the cores assigned to this rank (cores per node divided by the
//     number of ranks per node, so MPI/OpenMP/CUDA are never oversubscribed).
//
// Semantics are identical to the serial code: the same connectivity order,
// the same flux expression and accumulation order per element, the same
// double-buffered update and the same corner inflow/outflow materials.
// Elements are independent within an iteration, so parallel execution does
// not change any floating-point result.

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

// Local (per-rank) world: this rank's band of the global mesh.
struct World {
    std::vector<Material> materials;
    std::vector<ElementStatic> elements_static;
    std::vector<ElementDynamic> elements_dynamic;  // energies only materialised
                                                   // on the host at the end
};

// Material type IDs
constexpr idx_t DEFAULT_MAT_ID = 0;
constexpr idx_t INFLOW_MAT_ID = 1;
constexpr idx_t OUTFLOW_MAT_ID = 2;

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t err = (expr);                                              \
        if (err != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr,       \
                         __FILE__, __LINE__, cudaGetErrorString(err));         \
            std::abort();                                                      \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// Build this rank's band of the 2D square unstructured mesh.
// Rows [row_start, row_end) of the global n_elems_root x n_elems_root grid.
// Connectivity indices reference the extended on-device energy array:
//   [0, N)                 halo row from previous rank
//   [N, N + nlocal)        owned elements
//   [N + nlocal, N+nlocal+N) halo row from next rank
// Connection order matches the serial code exactly: (+1,0), (-1,0), (0,+1),
// (0,-1), skipping out-of-bounds neighbours.
// ---------------------------------------------------------------------------
void buildSquare2DLocal(World& world, const int n_elems_root,
                        const int row_start, const int row_end) {
    const int N = n_elems_root;
    const int nlocal = (row_end - row_start) * N;

    world.materials.emplace_back(Material{0.8, 0.0});    // Default material
    world.materials.emplace_back(Material{0.8, 0.5});    // Inflow material
    world.materials.emplace_back(Material{0.8, -0.5});   // Outflow material

    world.elements_static.resize(nlocal);
    world.elements_dynamic.resize(nlocal);

    auto ext_idx = [&](int gx, int gy) -> idx_t {
        if (gx < row_start) {           // neighbour in top halo row
            return static_cast<idx_t>(gy);
        }
        if (gx >= row_end) {            // neighbour in bottom halo row
            return static_cast<idx_t>(N + nlocal + gy);
        }
        return static_cast<idx_t>(N + (gx - row_start) * N + gy);
    };

    const int last = N - 1;
    const int offsets[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

#pragma omp parallel for schedule(static)
    for (int li = 0; li < nlocal; ++li) {
        const int x = row_start + li / N;
        const int y = li % N;
        ElementStatic& elem = world.elements_static[li];

        // Corner inflow/outflow materials (exactly as in the serial mesh).
        if ((x == 0 && y == 0) || (x == last && y == last)) {
            elem.material_idx = INFLOW_MAT_ID;
        } else if ((x == 0 && y == last) || (x == last && y == 0)) {
            elem.material_idx = OUTFLOW_MAT_ID;
        } else {
            elem.material_idx = DEFAULT_MAT_ID;
        }

        elem.num_connections = 0;
        for (int n = 0; n < 4; ++n) {
            const int nx = x + offsets[n][0];
            const int ny = y + offsets[n][1];
            if (nx >= 0 && nx < N && ny >= 0 && ny < N) {
                elem.connected_idx[elem.num_connections] = ext_idx(nx, ny);
                elem.connected_flux[elem.num_connections] = 1.0;
                elem.num_connections++;
            }
        }
        world.elements_dynamic[li].current_energy = 0.0;
        world.elements_dynamic[li].total_flux = 0.0;
    }
}

// Compute energy flux between two elements (serial semantics).
inline val_t computeFlux(const Material& mat, const ElementDynamic& this_elem,
                         val_t connection_flux, const ElementDynamic& other_elem) {
    return (other_elem.current_energy - this_elem.current_energy) *
           mat.transfer_coeff * connection_flux * 0.25;
}

// ---------------------------------------------------------------------------
// CUDA time-stepping kernel: one thread per owned element, connections in
// the original order, original flux expression evaluated verbatim.
// All connectivity arrays are slot-major SoA (conn[slot * nlocal + i]) so
// consecutive threads read consecutive addresses.
// energy_next receives only the owned band; total_flux is accumulated
// in place (each element is written exclusively by its own thread).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
updateKernel(const val_t* __restrict__ energy_cur_ext,
             val_t* __restrict__ energy_next,
             val_t* __restrict__ flux,
             const int* __restrict__ conn_idx,
             const val_t* __restrict__ conn_flux,
             const int* __restrict__ num_conn,
             const val_t* __restrict__ transfer_coeff,
             const val_t* __restrict__ external_flow,
             const int nlocal, const int halo_offset) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nlocal) return;

    const val_t my_energy = energy_cur_ext[halo_offset + i];
    val_t total_flux = external_flow[i];

    const int nc = num_conn[i];
    const val_t tc = transfer_coeff[i];
    for (int j = 0; j < nc; ++j) {
        const int slot = j * nlocal + i;
        const val_t other = energy_cur_ext[conn_idx[slot]];
        total_flux += (other - my_energy) * tc * conn_flux[slot] * 0.25;
    }

    energy_next[i] = my_energy + total_flux;
    flux[i] = flux[i] + std::fabs(total_flux);
}

// Empty kernel launched once before timing so CUDA module loading /
// context warm-up costs are not charged to the simulation.
__global__ void warmupKernel() {}

// Validate simulation results (host, global order -- unchanged semantics).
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

// Compute a simple hash of the results for verification.  XOR combination
// is associative/commutative, so rank-local partial hashes (using global
// indices) combine to exactly the serial hash.
uint64_t computeHashRange(const val_t* energy, const val_t* flux,
                          size_t n, size_t global_offset) {
    uint64_t hash = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint64_t gi = global_offset + i;
        const uint64_t* e_ptr = reinterpret_cast<const uint64_t*>(&energy[i]);
        const uint64_t* f_ptr = reinterpret_cast<const uint64_t*>(&flux[i]);
        hash ^= (*e_ptr + gi) * 0x9e3779b97f4a7c15ULL;
        hash ^= (*f_ptr + gi) * 0xbf58476d1ce4e5b9ULL;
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
            printUsage(argv[0]);
            return 0;
        } else {
            printf("Unknown option: %s\n", argv[i]);
            printUsage(argv[0]);
            return 1;
        }
    }

    // ---- MPI initialisation ------------------------------------------------
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Node-local communicator: ranks per node -> OpenMP threads and GPU id.
    MPI_Comm node_comm = MPI_COMM_NULL;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                        MPI_INFO_NULL, &node_comm);
    int node_rank = 0, node_size = 1;
    MPI_Comm_rank(node_comm, &node_rank);
    MPI_Comm_size(node_comm, &node_size);

    const int procs = omp_get_num_procs();
    const int threads_per_rank =
        std::min(64, std::max(1, procs / std::max(1, node_size)));
    omp_set_num_threads(threads_per_rank);

    // ---- CUDA device bound to this rank ------------------------------------
    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    const int device = dev_count > 0 ? (node_rank % dev_count) : 0;
    CUDA_CHECK(cudaSetDevice(device));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    const int N = n_elems_root;
    const size_t n_elems_global = static_cast<size_t>(N) * static_cast<size_t>(N);

    // Contiguous row-band decomposition (balanced to within one row).
    const int rows_base = size > 0 ? N / size : N;
    const int rows_rem = size > 0 ? N % size : 0;
    const int local_rows = rows_base + (rank < rows_rem ? 1 : 0);
    const int row_start = rank * rows_base + std::min(rank, rows_rem);
    const int row_end = row_start + local_rows;
    const int nlocal = local_rows * N;
    const int halo = N;  // one row each side

    if (rank == 0) {
        printf("Unstructured Mesh Energy Transfer Benchmark\n");
        printf("============================================\n");
        printf("Grid size: %d x %d = %zu elements\n", N, N, n_elems_global);
        printf("Iterations: %d\n", n_iters);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Parallelization: MPI (%d ranks) x OpenMP (%d threads/rank) x CUDA (%d device(s)/node)\n",
               size, threads_per_rank, dev_count);
        printf("\n");
    }

    // ---- Build local mesh (OpenMP) -----------------------------------------
    if (rank == 0) printf("Building unstructured mesh...\n");
    World world;
    buildSquare2DLocal(world, N, row_start, row_end);

    if (rank == 0) {
        const size_t static_mem = n_elems_global * sizeof(ElementStatic);
        const size_t dynamic_mem = n_elems_global * sizeof(ElementDynamic) * 2;
        const size_t total_mem = static_mem + dynamic_mem;
        printf("Memory usage: %.2f MB (static: %.2f MB, dynamic: %.2f MB)\n",
               total_mem / (1024.0 * 1024.0),
               static_mem / (1024.0 * 1024.0),
               dynamic_mem / (1024.0 * 1024.0));
        printf("\n");
    }

    // ---- AoS -> slot-major SoA conversion (OpenMP), upload to GPU ----------
    const size_t nloc_sz = static_cast<size_t>(std::max(nlocal, 1));
    std::vector<int> h_conn_idx(static_cast<size_t>(MAX_CONNECTIONS) * nloc_sz, 0);
    std::vector<val_t> h_conn_flux(static_cast<size_t>(MAX_CONNECTIONS) * nloc_sz, 0.0);
    std::vector<int> h_num_conn(nloc_sz, 0);
    std::vector<val_t> h_transfer(nloc_sz, 0.0);
    std::vector<val_t> h_ext(nloc_sz, 0.0);

#pragma omp parallel for schedule(static)
    for (int i = 0; i < nlocal; ++i) {
        const ElementStatic& e = world.elements_static[i];
        h_num_conn[i] = static_cast<int>(e.num_connections);
        const Material& mat = world.materials[e.material_idx];
        h_transfer[i] = mat.transfer_coeff;
        h_ext[i] = mat.external_flow;
        for (idx_t j = 0; j < e.num_connections; ++j) {
            const size_t slot = static_cast<size_t>(j) * nloc_sz + i;
            h_conn_idx[slot] = static_cast<int>(e.connected_idx[j]);
            h_conn_flux[slot] = e.connected_flux[j];
        }
    }

    val_t* d_energy_cur = nullptr;
    val_t* d_energy_nxt = nullptr;
    val_t* d_flux = nullptr;
    int* d_conn_idx = nullptr;
    val_t* d_conn_flux = nullptr;
    int* d_num_conn = nullptr;
    val_t* d_transfer = nullptr;
    val_t* d_ext = nullptr;

    const size_t ext_n = static_cast<size_t>(nlocal) + 2u * static_cast<size_t>(halo);
    CUDA_CHECK(cudaMalloc(&d_energy_cur, ext_n * sizeof(val_t)));
    CUDA_CHECK(cudaMalloc(&d_energy_nxt, ext_n * sizeof(val_t)));
    CUDA_CHECK(cudaMalloc(&d_flux, nloc_sz * sizeof(val_t)));
    CUDA_CHECK(cudaMalloc(&d_conn_idx,
                          static_cast<size_t>(MAX_CONNECTIONS) * nloc_sz * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_conn_flux,
                          static_cast<size_t>(MAX_CONNECTIONS) * nloc_sz * sizeof(val_t)));
    CUDA_CHECK(cudaMalloc(&d_num_conn, nloc_sz * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_transfer, nloc_sz * sizeof(val_t)));
    CUDA_CHECK(cudaMalloc(&d_ext, nloc_sz * sizeof(val_t)));
    CUDA_CHECK(cudaMemset(d_energy_cur, 0, ext_n * sizeof(val_t)));
    CUDA_CHECK(cudaMemset(d_energy_nxt, 0, ext_n * sizeof(val_t)));
    CUDA_CHECK(cudaMemset(d_flux, 0, nloc_sz * sizeof(val_t)));
    CUDA_CHECK(cudaMemcpyAsync(d_conn_idx, h_conn_idx.data(),
                               static_cast<size_t>(MAX_CONNECTIONS) * nloc_sz * sizeof(int),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_conn_flux, h_conn_flux.data(),
                               static_cast<size_t>(MAX_CONNECTIONS) * nloc_sz * sizeof(val_t),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_num_conn, h_num_conn.data(), nloc_sz * sizeof(int),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_transfer, h_transfer.data(), nloc_sz * sizeof(val_t),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_ext, h_ext.data(), nloc_sz * sizeof(val_t),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    // Host mesh no longer needed in AoS form except material list is baked in.
    world.elements_static.clear();
    world.elements_static.shrink_to_fit();

    // Pinned staging buffers for one halo row in each direction.
    val_t *send_first = nullptr, *send_last = nullptr;
    val_t *recv_top = nullptr, *recv_bottom = nullptr;
    const size_t halo_bytes = static_cast<size_t>(std::max(halo, 1)) * sizeof(val_t);
    CUDA_CHECK(cudaHostAlloc(&send_first, halo_bytes, cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc(&send_last, halo_bytes, cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc(&recv_top, halo_bytes, cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc(&recv_bottom, halo_bytes, cudaHostAllocPortable));
    std::memset(send_first, 0, halo_bytes);
    std::memset(send_last, 0, halo_bytes);

    if (rank == 0) printf("Running simulation...\n");
    warmupKernel<<<1, 1, 0, stream>>>();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    const int tag_to_next = 201;   // my last row  -> next rank's top halo
    const int tag_to_prev = 202;   // my first row -> prev rank's bottom halo
    const int blocks = nlocal > 0 ? (nlocal + 255) / 256 : 0;

    for (int iter = 0; iter < n_iters; ++iter) {
        // Stage boundary rows on the host (pinned, asynchronous).
        if (nlocal > 0 && halo > 0 && size > 1) {
            CUDA_CHECK(cudaMemcpyAsync(send_first, d_energy_cur + halo,
                                       halo_bytes, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(send_last,
                                       d_energy_cur + halo + nlocal - N,
                                       halo_bytes, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        // Halo exchange with neighbour ranks (non-blocking, overlapped).
        MPI_Request reqs[4];
        int nreq = 0;
        if (rank > 0) {
            MPI_Irecv(recv_top, halo, MPI_DOUBLE, rank - 1, tag_to_next,
                      MPI_COMM_WORLD, &reqs[nreq++]);
            MPI_Isend(send_first, halo, MPI_DOUBLE, rank - 1, tag_to_prev,
                      MPI_COMM_WORLD, &reqs[nreq++]);
        }
        if (rank < size - 1) {
            MPI_Irecv(recv_bottom, halo, MPI_DOUBLE, rank + 1, tag_to_prev,
                      MPI_COMM_WORLD, &reqs[nreq++]);
            MPI_Isend(send_last, halo, MPI_DOUBLE, rank + 1, tag_to_next,
                      MPI_COMM_WORLD, &reqs[nreq++]);
        }
        if (nreq > 0) MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);

        // Install halos into the current-energy (extended) device buffer.
        if (rank > 0 && halo > 0) {
            CUDA_CHECK(cudaMemcpyAsync(d_energy_cur, recv_top, halo_bytes,
                                       cudaMemcpyHostToDevice, stream));
        }
        if (rank < size - 1 && halo > 0) {
            CUDA_CHECK(cudaMemcpyAsync(d_energy_cur + halo + nlocal, recv_bottom,
                                       halo_bytes, cudaMemcpyHostToDevice, stream));
        }

        // Time-step update on the GPU.
        if (blocks > 0) {
            updateKernel<<<blocks, 256, 0, stream>>>(
                d_energy_cur, d_energy_nxt + halo, d_flux, d_conn_idx,
                d_conn_flux, d_num_conn, d_transfer, d_ext, nlocal, halo);
            // NOTE: halo padding of the next buffer is refreshed after each
            // swap before it is read; only the owned band is written here.
            std::swap(d_energy_cur, d_energy_nxt);
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));
    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    const double local_duration_ms =
        std::chrono::duration<double, std::milli>(end - start).count();
    double duration_ms = 0.0;
    MPI_Reduce(&local_duration_ms, &duration_ms, 1, MPI_DOUBLE, MPI_MAX, 0,
               MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Computation time: %.3f ms\n", duration_ms);
        const int n_measured_iters = std::max(n_iters - 1, 1);
        const double time_per_iter = duration_ms / n_measured_iters;
        const double giga_elems_per_sec =
            duration_ms > 0
                ? (n_measured_iters * static_cast<double>(n_elems_global)) /
                      (duration_ms / 1000.0) / 1e9
                : 0.0;
        const double gflops = giga_elems_per_sec * 22.0;
        printf("Performance:\n");
        printf("  Time per iteration: %.4f ms\n", time_per_iter);
        printf("  Elements/sec: %.4f GigaElements/s\n", giga_elems_per_sec);
        printf("  Performance: %.4f GFLOPS\n", gflops);
    }

    // ---- Bring owned energies/fluxes back to the host ----------------------
    std::vector<val_t> local_energy(static_cast<size_t>(std::max(nlocal, 0)));
    std::vector<val_t> local_flux(static_cast<size_t>(std::max(nlocal, 0)));
    if (nlocal > 0) {
        CUDA_CHECK(cudaMemcpy(local_energy.data(), d_energy_cur + halo,
                              static_cast<size_t>(nlocal) * sizeof(val_t),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(local_flux.data(), d_flux,
                              static_cast<size_t>(nlocal) * sizeof(val_t),
                              cudaMemcpyDeviceToHost));
    }

    // ---- Global hash (exact XOR reduction) ---------------------------------
    const uint64_t local_hash = computeHashRange(
        local_energy.data(), local_flux.data(), static_cast<size_t>(std::max(nlocal, 0)),
        static_cast<size_t>(row_start) * static_cast<size_t>(N));
    uint64_t global_hash = 0;
    MPI_Reduce(&local_hash, &global_hash, 1, MPI_UNSIGNED_LONG_LONG, MPI_BXOR, 0,
               MPI_COMM_WORLD);
    if (rank == 0) {
        printf("  Result hash: %016lX\n", static_cast<unsigned long>(global_hash));
        printf("\n");
    }

    // ---- Optional distributed gather for printing / validation -------------
    if (printResults || validate) {
        std::vector<int> counts(size), displs(size);
        for (int r = 0; r < size; ++r) {
            const int lr = rows_base + (r < rows_rem ? 1 : 0);
            counts[r] = lr * N;
            displs[r] = (r == 0) ? 0 : displs[r - 1] + counts[r - 1];
        }
        std::vector<val_t> global_energy;
        std::vector<val_t> global_flux;
        if (rank == 0) {
            global_energy.resize(n_elems_global);
            if (validate) global_flux.resize(n_elems_global);
        }
        MPI_Gatherv(local_energy.data(), nlocal, MPI_DOUBLE,
                    rank == 0 ? global_energy.data() : nullptr, counts.data(),
                    displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (validate) {
            MPI_Gatherv(local_flux.data(), nlocal, MPI_DOUBLE,
                        rank == 0 ? global_flux.data() : nullptr, counts.data(),
                        displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        }

        if (rank == 0 && printResults) {
            print_results(global_energy, "ElementEnergy");
        }
        if (rank == 0 && validate) {
            World global_world;
            global_world.elements_dynamic.resize(n_elems_global);
#pragma omp parallel for schedule(static) if (n_elems_global > 65536)
            for (size_t i = 0; i < n_elems_global; ++i) {
                global_world.elements_dynamic[i].current_energy = global_energy[i];
                global_world.elements_dynamic[i].total_flux = global_flux[i];
            }
            if (!validateResults(global_world)) {
                MPI_Finalize();
                return 1;
            }
        }
        MPI_Barrier(MPI_COMM_WORLD);
    }

    // ---- Cleanup ------------------------------------------------------------
    CUDA_CHECK(cudaFree(d_energy_cur));
    CUDA_CHECK(cudaFree(d_energy_nxt));
    CUDA_CHECK(cudaFree(d_flux));
    CUDA_CHECK(cudaFree(d_conn_idx));
    CUDA_CHECK(cudaFree(d_conn_flux));
    CUDA_CHECK(cudaFree(d_num_conn));
    CUDA_CHECK(cudaFree(d_transfer));
    CUDA_CHECK(cudaFree(d_ext));
    CUDA_CHECK(cudaFreeHost(send_first));
    CUDA_CHECK(cudaFreeHost(send_last));
    CUDA_CHECK(cudaFreeHost(recv_top));
    CUDA_CHECK(cudaFreeHost(recv_bottom));
    CUDA_CHECK(cudaStreamDestroy(stream));
    MPI_Comm_free(&node_comm);
    MPI_Finalize();
    return 0;
}
