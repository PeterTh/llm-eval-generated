// Hybrid MPI + OpenMP + CUDA unstructured-mesh energy-transfer benchmark.
//
// Parallelization strategy (applied unconditionally):
//   * MPI: 1-D row-block decomposition of the square mesh.  Each rank owns a
//     contiguous slab of rows and exchanges one boundary row ("halo") with
//     each neighbour rank every iteration (non-blocking send/recv).
//   * CUDA: the stencil update kernel runs on the GPU (one rank per GPU).
//     All static connectivity (flattened to SoA arrays) and both dynamic
//     fields live in device memory for the whole run; only the two halo
//     rows cross the bus per iteration (through pinned host staging).
//   * OpenMP: host-side work -- mesh construction, packing of gathered
//     results, and the validation/hash reductions -- runs on the host
//     threads of each rank.
//
// Semantics are preserved exactly: the per-element update adds the external
// flow first, then the per-connection fluxes in the original connection
// order, using the original arithmetic expression.  (--fmad=false in the
// build keeps the GPU rounding identical to the scalar reference.)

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

// Dynamic state for each element (kept for validation / hashing / output)
struct ElementDynamic {
    val_t current_energy;
    val_t total_flux;
};

// Material type IDs
constexpr idx_t DEFAULT_MAT_ID = 0;
constexpr idx_t INFLOW_MAT_ID = 1;
constexpr idx_t OUTFLOW_MAT_ID = 2;

static void cudaCheck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

// ---------------------------------------------------------------------------
// Per-rank local world: owned row slab plus one ghost row above and below.
// Device arrays are laid out as [ghost_top | owned rows | ghost_bottom].
// ---------------------------------------------------------------------------
struct LocalWorld {
    int n_root = 0;          // global NxN grid root
    int x0 = 0, x1 = 0;      // owned global rows [x0, x1)
    int rows_owned = 0;
    size_t n_owned = 0;      // rows_owned * n_root
    size_t n_local = 0;      // n_owned + ghost rows
    size_t ghost_top = 0;    // number of ghost elements before owned block

    // Static data (host copies, uploaded once)
    std::vector<Material> materials;
    std::vector<int> num_conn;        // [n_owned]
    std::vector<int> neigh;           // [n_owned * MAX_CONNECTIONS], local indices
    std::vector<val_t> conn_flux;     // [n_owned * MAX_CONNECTIONS]
    std::vector<val_t> coeff;         // [n_owned] transfer coefficient
    std::vector<val_t> ext_flow;      // [n_owned] external flow

    // Device data
    int* d_neigh = nullptr;
    val_t* d_conn_flux = nullptr;
    const int* d_num_conn = nullptr;
    const val_t* d_coeff = nullptr;
    const val_t* d_ext = nullptr;
    val_t* d_energy[2] = {nullptr, nullptr};
    val_t* d_flux[2] = {nullptr, nullptr};
    int cur = 0;  // index of current-time buffers

    // Pinned staging for halo rows and boundary copies
    val_t* h_send_top = nullptr;    // owned top row    -> prev rank
    val_t* h_send_bot = nullptr;    // owned bottom row -> next rank
    val_t* h_recv_top = nullptr;    // prev rank's bottom row -> ghost top
    val_t* h_recv_bot = nullptr;    // next rank's top row    -> ghost bottom
};

// Build this rank's row slab of the square 2D mesh.  Connectivity order and
// corner-material assignment order match the original buildSquare2D.
static void buildLocalMesh(LocalWorld& w, int rank, int size) {
    const int n_root = w.n_root;
    const int last = n_root - 1;

    w.materials.emplace_back(Material{0.8, 0.0});
    w.materials.emplace_back(Material{0.8, 0.5});
    w.materials.emplace_back(Material{0.8, -0.5});

    // Balanced row partition (first `rem` ranks get one extra row).  Ranks
    // beyond the number of rows stay idle (eff < size) and own nothing.
    const int eff = std::min(size, n_root);
    if (rank >= eff) {
        w.rows_owned = 0;
        w.x0 = w.x1 = 0;
    } else {
        const int base = n_root / eff;
        const int rem = n_root % eff;
        w.rows_owned = base + (rank < rem ? 1 : 0);
        w.x0 = rank * base + std::min(rank, rem);
        w.x1 = w.x0 + w.rows_owned;
    }

    w.n_owned = static_cast<size_t>(w.rows_owned) * n_root;
    const size_t ghost_rows = (w.x0 > 0 ? 1u : 0u) + (w.x1 < n_root ? 1u : 0u);
    w.ghost_top = (w.x0 > 0) ? static_cast<size_t>(n_root) : 0;
    w.n_local = w.n_owned + ghost_rows * n_root;

    w.num_conn.assign(w.n_owned, 0);
    w.neigh.assign(w.n_owned * MAX_CONNECTIONS, 0);
    w.conn_flux.assign(w.n_owned * MAX_CONNECTIONS, 0.0);
    w.coeff.assign(w.n_owned, 0.0);
    w.ext_flow.assign(w.n_owned, 0.0);

    const int offsets[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

    #pragma omp parallel for schedule(static)
    for (int grow = w.x0; grow < w.x1; ++grow) {
        for (int gy = 0; gy < n_root; ++gy) {
            const size_t li = static_cast<size_t>(grow - w.x0) * n_root + gy;

            // Corner materials, assigned in the original order.
            idx_t mat = DEFAULT_MAT_ID;
            if (grow == 0 && gy == 0) mat = INFLOW_MAT_ID;
            if (grow == 0 && gy == last) mat = OUTFLOW_MAT_ID;
            if (grow == last && gy == 0) mat = OUTFLOW_MAT_ID;
            if (grow == last && gy == last) mat = INFLOW_MAT_ID;
            const Material& m = w.materials[mat];
            w.coeff[li] = m.transfer_coeff;
            w.ext_flow[li] = m.external_flow;

            int nc = 0;
            for (int n = 0; n < 4; ++n) {
                const int nx = grow + offsets[n][0];
                const int ny = gy + offsets[n][1];
                if (nx >= 0 && nx < n_root && ny >= 0 && ny < n_root) {
                    // Global neighbour -> local (incl. ghost) index.
                    const int lrow = nx - w.x0;  // in [-1, rows_owned]
                    w.neigh[li * MAX_CONNECTIONS + nc] =
                        static_cast<int>(w.ghost_top +
                                         static_cast<size_t>(lrow) * n_root + ny);
                    w.conn_flux[li * MAX_CONNECTIONS + nc] = 1.0;
                    ++nc;
                }
            }
            w.num_conn[li] = nc;
        }
    }
}

// Upload static data to the device and allocate dynamic/pinned buffers.
static void allocateDevice(LocalWorld& w) {
    const size_t n = w.n_owned;
    const size_t ncells = n * MAX_CONNECTIONS;
    const size_t nloc = w.n_local;

    cudaCheck(cudaMalloc(&w.d_neigh, ncells * sizeof(int)), "malloc neigh");
    cudaCheck(cudaMalloc(&w.d_conn_flux, ncells * sizeof(val_t)), "malloc conn_flux");
    cudaCheck(cudaMalloc(const_cast<int**>(&w.d_num_conn), n * sizeof(int)), "malloc num_conn");
    cudaCheck(cudaMalloc(const_cast<val_t**>(&w.d_coeff), n * sizeof(val_t)), "malloc coeff");
    cudaCheck(cudaMalloc(const_cast<val_t**>(&w.d_ext), n * sizeof(val_t)), "malloc ext");
    cudaCheck(cudaMemcpy(w.d_neigh, w.neigh.data(), ncells * sizeof(int),
                         cudaMemcpyHostToDevice), "copy neigh");
    cudaCheck(cudaMemcpy(w.d_conn_flux, w.conn_flux.data(), ncells * sizeof(val_t),
                         cudaMemcpyHostToDevice), "copy conn_flux");
    cudaCheck(cudaMemcpy(const_cast<int*>(w.d_num_conn), w.num_conn.data(), n * sizeof(int),
                         cudaMemcpyHostToDevice), "copy num_conn");
    cudaCheck(cudaMemcpy(const_cast<val_t*>(w.d_coeff), w.coeff.data(), n * sizeof(val_t),
                         cudaMemcpyHostToDevice), "copy coeff");
    cudaCheck(cudaMemcpy(const_cast<val_t*>(w.d_ext), w.ext_flow.data(), n * sizeof(val_t),
                         cudaMemcpyHostToDevice), "copy ext");

    for (int b = 0; b < 2; ++b) {
        cudaCheck(cudaMalloc(&w.d_energy[b], nloc * sizeof(val_t)), "malloc energy");
        cudaCheck(cudaMalloc(&w.d_flux[b], nloc * sizeof(val_t)), "malloc flux");
        cudaCheck(cudaMemset(w.d_energy[b], 0, nloc * sizeof(val_t)), "memset energy");
        cudaCheck(cudaMemset(w.d_flux[b], 0, nloc * sizeof(val_t)), "memset flux");
    }

    const size_t row_bytes = static_cast<size_t>(w.n_root) * sizeof(val_t);
    cudaCheck(cudaHostAlloc(&w.h_send_top, row_bytes, cudaHostAllocDefault), "pinned send_top");
    cudaCheck(cudaHostAlloc(&w.h_send_bot, row_bytes, cudaHostAllocDefault), "pinned send_bot");
    cudaCheck(cudaHostAlloc(&w.h_recv_top, row_bytes, cudaHostAllocDefault), "pinned recv_top");
    cudaCheck(cudaHostAlloc(&w.h_recv_bot, row_bytes, cudaHostAllocDefault), "pinned recv_bot");
}

static void freeDevice(LocalWorld& w) {
    cudaFree(w.d_neigh);
    cudaFree(w.d_conn_flux);
    cudaFree(const_cast<int*>(w.d_num_conn));
    cudaFree(const_cast<val_t*>(w.d_coeff));
    cudaFree(const_cast<val_t*>(w.d_ext));
    for (int b = 0; b < 2; ++b) {
        cudaFree(w.d_energy[b]);
        cudaFree(w.d_flux[b]);
    }
    cudaFreeHost(w.h_send_top);
    cudaFreeHost(w.h_send_bot);
    cudaFreeHost(w.h_recv_top);
    cudaFreeHost(w.h_recv_bot);
}

// One Jacobi-style stencil sweep over the owned elements.  The arithmetic
// per connection intentionally matches the original computeFlux():
//   total += (E_nb - E) * transfer_coeff * connection_flux * 0.25
// with connections visited in their stored order.
__global__ void stencilKernel(const int* __restrict__ neigh,
                              const val_t* __restrict__ conn_flux,
                              const int* __restrict__ num_conn,
                              const val_t* __restrict__ coeff,
                              const val_t* __restrict__ ext_flow,
                              const val_t* __restrict__ energy_in,
                              const val_t* __restrict__ flux_in,
                              val_t* __restrict__ energy_out,
                              val_t* __restrict__ flux_out,
                              size_t ghost_top, size_t n_owned) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n_owned) return;

    const size_t li = ghost_top + i;
    const val_t self = energy_in[li];
    const val_t c = coeff[i];
    val_t total_flux = ext_flow[i];

    const int* nb = neigh + i * MAX_CONNECTIONS;
    const val_t* cf = conn_flux + i * MAX_CONNECTIONS;
    const int nc = num_conn[i];
    for (int j = 0; j < nc; ++j) {
        total_flux += (energy_in[nb[j]] - self) * c * cf[j] * 0.25;
    }

    energy_out[li] = self + total_flux;
    flux_out[li] = flux_in[li] + fabs(total_flux);
}

// Warm up the device (module load / first-launch overhead) before timing.
// Writes into the alternate buffer, so the current state is untouched.
static void warmupDevice(LocalWorld& w) {
    if (w.n_owned == 0) return;
    const int threads = 256;
    const size_t blocks = (w.n_owned + threads - 1) / threads;
    stencilKernel<<<static_cast<unsigned int>(blocks), threads>>>(
        w.d_neigh, w.d_conn_flux, w.d_num_conn, w.d_coeff, w.d_ext,
        w.d_energy[w.cur], w.d_flux[w.cur],
        w.d_energy[w.cur ^ 1], w.d_flux[w.cur ^ 1],
        w.ghost_top, w.n_owned);
    cudaCheck(cudaGetLastError(), "warmup launch");
    cudaCheck(cudaDeviceSynchronize(), "warmup sync");
}

// Run the simulation: MPI halo exchange + CUDA kernel per iteration.
static void runSimulation(LocalWorld& w, int rank, int size, int n_iters) {
    const int n_root = w.n_root;
    const size_t row = static_cast<size_t>(n_root);
    const int eff = std::min(size, n_root);  // ranks >= eff are idle
    const bool has_prev = (rank > 0 && rank < eff);
    const bool has_next = (rank + 1 < eff);
    const size_t row_bytes = row * sizeof(val_t);

    // Offsets (in elements) of the owned top/bottom rows in the local layout.
    const size_t top_off = w.ghost_top;
    const size_t bot_off = w.ghost_top + (w.rows_owned > 0 ? (w.rows_owned - 1) * row : 0);

    enum { TAG_TO_NEXT = 1, TAG_TO_PREV = 2 };

    for (int iter = 0; iter < n_iters; ++iter) {
        val_t* energy_cur = w.d_energy[w.cur];

        if (eff > 1 && w.n_owned > 0) {
            // Stage my boundary rows in pinned host memory.
            if (has_prev) {
                cudaCheck(cudaMemcpyAsync(w.h_send_top, energy_cur + top_off, row_bytes,
                                          cudaMemcpyDeviceToHost, 0), "D2H top row");
            }
            if (has_next) {
                cudaCheck(cudaMemcpyAsync(w.h_send_bot, energy_cur + bot_off, row_bytes,
                                          cudaMemcpyDeviceToHost, 0), "D2H bottom row");
            }
            cudaCheck(cudaStreamSynchronize(0), "sync after D2H");

            // Exchange: bottom row -> next (tag 1), top row -> prev (tag 2).
            MPI_Request reqs[4];
            int nreq = 0;
            if (has_next) {
                // Next rank sends us its top row with TAG_TO_PREV.
                MPI_Irecv(w.h_recv_bot, n_root, MPI_DOUBLE, rank + 1, TAG_TO_PREV,
                          MPI_COMM_WORLD, &reqs[nreq++]);
                MPI_Isend(w.h_send_bot, n_root, MPI_DOUBLE, rank + 1, TAG_TO_NEXT,
                          MPI_COMM_WORLD, &reqs[nreq++]);
            }
            if (has_prev) {
                // Prev rank sends us its bottom row with TAG_TO_NEXT.
                MPI_Irecv(w.h_recv_top, n_root, MPI_DOUBLE, rank - 1, TAG_TO_NEXT,
                          MPI_COMM_WORLD, &reqs[nreq++]);
                MPI_Isend(w.h_send_top, n_root, MPI_DOUBLE, rank - 1, TAG_TO_PREV,
                          MPI_COMM_WORLD, &reqs[nreq++]);
            }
            MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);

            // Install received rows as ghost rows.
            if (has_prev) {
                cudaCheck(cudaMemcpyAsync(energy_cur, w.h_recv_top, row_bytes,
                                          cudaMemcpyHostToDevice, 0), "H2D ghost top");
            }
            if (has_next) {
                cudaCheck(cudaMemcpyAsync(energy_cur + w.ghost_top + w.n_owned, w.h_recv_bot,
                                          row_bytes, cudaMemcpyHostToDevice, 0), "H2D ghost bottom");
            }
        }

        if (w.n_owned > 0) {
            const int threads = 256;
            const size_t blocks = (w.n_owned + threads - 1) / threads;
            stencilKernel<<<static_cast<unsigned int>(blocks), threads>>>(
                w.d_neigh, w.d_conn_flux, w.d_num_conn, w.d_coeff, w.d_ext,
                w.d_energy[w.cur], w.d_flux[w.cur],
                w.d_energy[w.cur ^ 1], w.d_flux[w.cur ^ 1],
                w.ghost_top, w.n_owned);
            cudaCheck(cudaGetLastError(), "kernel launch");
            cudaCheck(cudaDeviceSynchronize(), "kernel sync");
        }

        w.cur ^= 1;  // swap buffers
    }
}

// Copy this rank's owned (energy, flux) pairs back to the host, interleaved.
static std::vector<val_t> packOwned(const LocalWorld& w) {
    std::vector<val_t> packed(2 * w.n_owned);
    if (w.n_owned == 0) return packed;

    std::vector<val_t> energy(w.n_owned), flux(w.n_owned);
    cudaCheck(cudaMemcpy(energy.data(), w.d_energy[w.cur] + w.ghost_top,
                         w.n_owned * sizeof(val_t), cudaMemcpyDeviceToHost), "D2H energy");
    cudaCheck(cudaMemcpy(flux.data(), w.d_flux[w.cur] + w.ghost_top,
                         w.n_owned * sizeof(val_t), cudaMemcpyDeviceToHost), "D2H flux");

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < w.n_owned; ++i) {
        packed[2 * i] = energy[i];
        packed[2 * i + 1] = flux[i];
    }
    return packed;
}

// Gather all ranks' owned data, in global order, onto rank 0.
static std::vector<ElementDynamic> gatherToRoot(const LocalWorld& w, int rank, int size) {
    std::vector<ElementDynamic> full;
    const size_t n_total = static_cast<size_t>(w.n_root) * w.n_root;
    if (size == 1) {
        std::vector<val_t> packed = packOwned(w);
        full.resize(w.n_owned);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < w.n_owned; ++i) {
            full[i].current_energy = packed[2 * i];
            full[i].total_flux = packed[2 * i + 1];
        }
        return full;
    }

    std::vector<val_t> packed = packOwned(w);
    if (rank == 0) {
        // Receive counts/displacements (in interleaved doubles).
        std::vector<int> counts(size), displs(size);
        int offset = 0;
        const int eff = std::min(size, w.n_root);
        for (int r = 0; r < size; ++r) {
            const int base = (eff > 0) ? w.n_root / eff : 0;
            const int rem = (eff > 0) ? w.n_root % eff : 0;
            const int rows_r = (r < eff) ? base + (r < rem ? 1 : 0) : 0;
            counts[r] = 2 * rows_r * w.n_root;
            displs[r] = offset;
            offset += counts[r];
        }
        std::vector<val_t> gathered(2 * n_total);
        MPI_Gatherv(packed.data(), static_cast<int>(packed.size()), MPI_DOUBLE,
                    gathered.data(), counts.data(), displs.data(), MPI_DOUBLE,
                    0, MPI_COMM_WORLD);
        full.resize(n_total);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n_total; ++i) {
            full[i].current_energy = gathered[2 * i];
            full[i].total_flux = gathered[2 * i + 1];
        }
    } else {
        MPI_Gatherv(packed.data(), static_cast<int>(packed.size()), MPI_DOUBLE,
                    nullptr, nullptr, nullptr, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }
    return full;
}

// Validate simulation results (rank 0, uses the gathered global field)
static bool validateResults(const std::vector<ElementDynamic>& elems) {
    val_t energy_sum = 0.0;
    val_t flux_sum = 0.0;
    val_t energy_max = std::numeric_limits<val_t>::lowest();
    val_t energy_min = std::numeric_limits<val_t>::max();

    #pragma omp parallel for reduction(+:energy_sum, flux_sum) \
        reduction(max:energy_max) reduction(min:energy_min) schedule(static)
    for (const auto& elem : elems) {
        energy_sum += elem.current_energy;
        flux_sum += elem.total_flux;
        if (elem.current_energy > energy_max) energy_max = elem.current_energy;
        if (elem.current_energy < energy_min) energy_min = elem.current_energy;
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

// Compute a simple hash of the results for verification (order-independent
// XOR reduction, so the OpenMP reduction reproduces the serial hash).
static uint64_t computeHash(const std::vector<ElementDynamic>& elements) {
    uint64_t hash = 0;
    #pragma omp parallel for reduction(^:hash) schedule(static)
    for (size_t i = 0; i < elements.size(); ++i) {
        const uint64_t* e_ptr = reinterpret_cast<const uint64_t*>(&elements[i].current_energy);
        const uint64_t* f_ptr = reinterpret_cast<const uint64_t*>(&elements[i].total_flux);
        const uint64_t h = ((*e_ptr + i) * 0x9e3779b97f4a7c15ULL) ^
                           ((*f_ptr + i) * 0xbf58476d1ce4e5b9ULL);
        hash ^= h;
    }
    return hash;
}

static void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Grid size (NxN elements) (default: 512)\n");
    printf("  -i <num>     Number of simulation iterations (default: 10)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int main(int argc, char** argv) {
    // Hybrid launch: funneled MPI (single thread issues MPI calls), OpenMP
    // host threads per rank, one CUDA device per rank.
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const bool is_root = (rank == 0);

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
            if (is_root) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (is_root) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }
    if (n_elems_root < 1) n_elems_root = 1;
    if (n_iters < 0) n_iters = 0;

    const size_t n_elems = static_cast<size_t>(n_elems_root) * n_elems_root;

    // One GPU per rank: prefer the launcher-provided local rank.
    int device_count = 0;
    cudaCheck(cudaGetDeviceCount(&device_count), "device count");
    if (device_count < 1) {
        fprintf(stderr, "No CUDA device available\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int local_rank = rank;
    if (const char* env = getenv("OMPI_COMM_WORLD_LOCAL_RANK")) local_rank = atoi(env);
    else if (const char* env = getenv("SLURM_LOCALID")) local_rank = atoi(env);
    cudaCheck(cudaSetDevice(local_rank % device_count), "set device");

    if (is_root) {
        printf("Unstructured Mesh Energy Transfer Benchmark\n");
        printf("============================================\n");
        printf("Grid size: %d x %d = %zu elements\n", n_elems_root, n_elems_root, n_elems);
        printf("Iterations: %d\n", n_iters);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("MPI ranks: %d, OpenMP threads/rank: %d, GPUs: %d\n",
               size, omp_get_max_threads(), device_count);
        printf("\n");
        printf("Building unstructured mesh...\n");
    }

    LocalWorld world;
    world.n_root = n_elems_root;
    buildLocalMesh(world, rank, size);
    allocateDevice(world);

    if (is_root) {
        const size_t static_mem = n_elems * (sizeof(idx_t) * (2 + MAX_CONNECTIONS) +
                                             sizeof(val_t) * MAX_CONNECTIONS);
        const size_t dynamic_mem = n_elems * sizeof(ElementDynamic) * 2;
        const size_t total_mem = static_mem + dynamic_mem;
        printf("Memory usage: %.2f MB (static: %.2f MB, dynamic: %.2f MB)\n",
               total_mem / (1024.0 * 1024.0),
               static_mem / (1024.0 * 1024.0),
               dynamic_mem / (1024.0 * 1024.0));
        printf("\n");
        printf("Running simulation...\n");
    }

    warmupDevice(world);

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    runSimulation(world, rank, size, n_iters);

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    const double local_elapsed_s =
        std::chrono::duration_cast<std::chrono::duration<double>>(end - start).count();
    double elapsed_s = 0.0;
    MPI_Reduce(&local_elapsed_s, &elapsed_s, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    const long long duration_ms = static_cast<long long>(elapsed_s * 1000.0);

    // Gather the full field on rank 0 for hashing / output / validation.
    std::vector<ElementDynamic> global;
    if (is_root || size == 1) global = gatherToRoot(world, rank, size);
    else gatherToRoot(world, rank, size);

    freeDevice(world);

    int exit_code = 0;
    if (is_root) {
        printf("Computation time: %lld ms\n", duration_ms);

        const int n_measured_iters = std::max(n_iters - 1, 1);
        const double time_per_iter = (elapsed_s * 1000.0) / n_measured_iters;
        const double denom_s = std::max(elapsed_s, 1e-9);
        const double giga_elems_per_sec =
            (n_measured_iters * static_cast<double>(n_elems)) / denom_s / 1e9;
        const double gflops = giga_elems_per_sec * 22.0;

        printf("Performance:\n");
        printf("  Time per iteration: %.4f ms\n", time_per_iter);
        printf("  Elements/sec: %.4f GigaElements/s\n", giga_elems_per_sec);
        printf("  Performance: %.4f GFLOPS\n", gflops);

        const uint64_t hash = computeHash(global);
        printf("  Result hash: %016lX\n", hash);
        printf("\n");

        if (printResults) {
            std::vector<double> energyData;
            energyData.reserve(global.size());
            for (const auto& elem : global) energyData.push_back(elem.current_energy);
            print_results(energyData, "ElementEnergy");
        }

        if (validate) {
            bool valid = validateResults(global);
            if (!valid) exit_code = 1;
        }
    }

    MPI_Bcast(&exit_code, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return exit_code;
}
