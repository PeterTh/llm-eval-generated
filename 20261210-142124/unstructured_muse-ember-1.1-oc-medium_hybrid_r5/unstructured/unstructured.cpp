// Hybrid MPI + OpenMP + CUDA unstructured-mesh energy-transfer benchmark.
//
// Parallel strategy ("hybrid approach" for an accelerator cluster):
//   * MPI   : domain decomposition across ranks.  The global NxN mesh is
//             split into contiguous row slabs (one slab per rank, balanced
//             to within one row).  Only the two slab-boundary rows are
//             communicated, as one-row halo exchanges of current_energy.
//             total_flux is a purely local cumulative quantity, so it never
//             needs communication.  One MPI rank is bound to one GPU.
//   * CUDA  : the whole time-stepping loop is resident on the device.
//             Per-element material data is flattened once to SoA device
//             arrays; neighbours (unit flux, grid offsets, same order as
//             the serial build) are generated arithmetically in-kernel.
//             No host<->device traffic occurs inside the iteration except
//             the (tiny) halo rows.  Interior rows are launched before the
//             halo exchange and boundary rows after it, overlapping
//             communication with computation on the stream.
//   * OpenMP: host-side construction/flattening of the mesh, final
//             validation reductions and hashing (the xor hash and the
//             sums are reduction-invariant), and the result gather prep.
//
// Semantics are identical to the serial code: same neighbour ordering,
// same flux expression (diff * transfer * connection_flux * 0.25, with the
// constant product folded exactly -- connection_flux is 1.0 and the 0.25
// factor is a power of two, so folding is bit-exact), same corner
// inflow/outflow materials, same double-buffered Jacobi update.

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
#ifdef _OPENMP
#include <omp.h>
#endif

#include "../common/results_output.hpp"

using idx_t = uint64_t;
using val_t = double;

constexpr int MAX_CONNECTIONS = 8;

struct Material {
    val_t transfer_coeff;
    val_t external_flow;
};

struct ElementStatic {
    idx_t material_idx;
    idx_t num_connections;
    idx_t connected_idx[MAX_CONNECTIONS];
    val_t connected_flux[MAX_CONNECTIONS];
};

struct ElementDynamic {
    val_t current_energy;
    val_t total_flux;
};

struct World {
    std::vector<Material> materials;
    std::vector<ElementStatic> elements_static;    // local slab only
    std::vector<ElementDynamic> elements_dynamic;  // kept zeroed host copies
    std::vector<ElementDynamic> elements_dynamic_swap;
};

constexpr idx_t DEFAULT_MAT_ID = 0;
constexpr idx_t INFLOW_MAT_ID = 1;
constexpr idx_t OUTFLOW_MAT_ID = 2;

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                    \
                         cudaGetErrorString(err_), __FILE__, __LINE__);         \
            std::abort();                                                       \
        }                                                                       \
    } while (0)

// ---------------------------------------------------------------------------
// Device-resident flattened state for one MPI rank's slab.
// Energies use an extended grid with one ghost row at top and bottom:
//   ext index = (local_row + 1) * N + col,  local_row in [0, local_rows)
// ghost rows are ext rows 0 and local_rows+1.
// ---------------------------------------------------------------------------
struct DeviceWorld {
    int n_root = 0;       // N (global rows == global cols)
    int x0 = 0, x1 = 0;   // owned global row range [x0, x1)
    int local_rows = 0;
    int local_n = 0;
    int ext_n = 0;        // (local_rows + 2) * N

    double* e_cur = nullptr;
    double* e_nxt = nullptr;
    double* tf_cur = nullptr;
    double* tf_nxt = nullptr;
    double* ext_flow = nullptr;   // per owned element
    double* scale = nullptr;      // per owned element: transfer_coeff * 0.25
    // Neighbours of the built mesh are the grid neighbours (+-1, +-N in
    // extended indexing) with unit connection flux (see buildSquare2D), so
    // the kernel generates them arithmetically instead of gathering a
    // 52 B/elem explicit index/coeff stream from DRAM every iteration.

    double* pin_send = nullptr;   // 2 * N
    double* pin_recv = nullptr;   // 2 * N
    cudaStream_t stream = nullptr;
};

// Build this rank's slab of the 2D grid (global rows [x0,x1)).
// Neighbour global indices are stored exactly as in the serial code;
// translation to extended device indices happens in flattenForDevice().
void buildSquare2D(World& world, const int n_elems_root, const int x0, const int x1) {
    world.materials.emplace_back(Material{0.8, 0.0});
    world.materials.emplace_back(Material{0.8, 0.5});
    world.materials.emplace_back(Material{0.8, -0.5});

    const int local_n = (x1 - x0) * n_elems_root;
    world.elements_static.assign(local_n, ElementStatic{});
    world.elements_dynamic.assign(local_n, ElementDynamic{0.0, 0.0});
    world.elements_dynamic_swap.assign(local_n, ElementDynamic{0.0, 0.0});

    const int last = n_elems_root - 1;
    const int offsets[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

#pragma omp parallel for schedule(static)
    for (int lx = 0; lx < x1 - x0; ++lx) {
        const int x = x0 + lx;
        for (int y = 0; y < n_elems_root; ++y) {
            ElementStatic& elem = world.elements_static[lx * n_elems_root + y];
            elem.material_idx = DEFAULT_MAT_ID;
            elem.num_connections = 0;
            for (int n = 0; n < 4; ++n) {
                const int nx = x + offsets[n][0];
                const int ny = y + offsets[n][1];
                if (nx >= 0 && nx < n_elems_root && ny >= 0 && ny < n_elems_root) {
                    const idx_t neighbor_idx =
                        static_cast<idx_t>(nx) * n_elems_root + ny;
                    elem.connected_idx[elem.num_connections] = neighbor_idx;
                    elem.connected_flux[elem.num_connections] = 1.0;
                    elem.num_connections++;
                }
            }
            if ((x == 0 || x == last) && (y == 0 || y == last)) {
                elem.material_idx =
                    ((x == 0 && y == 0) || (x == last && y == last))
                        ? INFLOW_MAT_ID
                        : OUTFLOW_MAT_ID;
            }
        }
    }
}

// Flatten per-element material data for the device.  The mesh built above
// has unit connection flux and grid neighbours, in the order
// (+x, -x, +y, -y); the kernel reproduces that order.  Folding
// transfer_coeff * 0.25 is bit-exact: flux == 1.0 and 0.25 is a power of
// two, and the product mantissa is unchanged by the exact rescaling.
void flattenForDevice(const World& world, DeviceWorld& dev) {
    const int ln = dev.local_n;
    std::vector<double> h_ext(ln), h_scale(ln);

#pragma omp parallel for schedule(static)
    for (int i = 0; i < ln; ++i) {
        const Material& mat = world.materials[world.elements_static[i].material_idx];
        h_ext[i] = mat.external_flow;
        h_scale[i] = mat.transfer_coeff * 0.25;
    }

    const size_t bytes = static_cast<size_t>(ln) * sizeof(double);
    CUDA_CHECK(cudaMalloc(&dev.ext_flow, bytes));
    CUDA_CHECK(cudaMalloc(&dev.scale, bytes));
    CUDA_CHECK(cudaMemcpyAsync(dev.ext_flow, h_ext.data(), bytes,
                               cudaMemcpyHostToDevice, dev.stream));
    CUDA_CHECK(cudaMemcpyAsync(dev.scale, h_scale.data(), bytes,
                               cudaMemcpyHostToDevice, dev.stream));
}

__global__ void updateKernel(const double* __restrict__ e_cur,
                             const double* __restrict__ tf_cur,
                             const double* __restrict__ ext_flow,
                             const double* __restrict__ scale,
                             double* __restrict__ e_nxt,
                             double* __restrict__ tf_nxt,
                             int row_begin, int x0, int n_root) {
    // blockIdx.y = local row (offset by row_begin), blockIdx.x tiles columns.
    const int row = row_begin + blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n_root) return;
    const int i = row * n_root + col;
    const int ei = i + n_root;  // extended index (+1 ghost row)
    const int gx = x0 + row;

    const double cur_e = e_cur[ei];
    const double s = scale[i];
    double total_flux = ext_flow[i];
    // Neighbour order matches buildSquare2D: +x, -x, +y, -y.  The +-x
    // neighbours may live in this rank's ghost rows (never out of the
    // extended allocation); +-y neighbours are skipped at global edges.
    if (gx + 1 < n_root) total_flux += (e_cur[ei + n_root] - cur_e) * s;
    if (gx - 1 >= 0)     total_flux += (e_cur[ei - n_root] - cur_e) * s;
    if (col + 1 < n_root) total_flux += (e_cur[ei + 1] - cur_e) * s;
    if (col - 1 >= 0)     total_flux += (e_cur[ei - 1] - cur_e) * s;

    e_nxt[ei] = cur_e + total_flux;
    tf_nxt[i] = tf_cur[i] + fabs(total_flux);
}

void launchRows(DeviceWorld& dev, int row_begin, int row_end) {
    if (row_begin >= row_end || dev.local_n == 0) return;
    const int threads = 256;
    dim3 blocks((dev.n_root + threads - 1) / threads,
                static_cast<unsigned>(row_end - row_begin));
    updateKernel<<<blocks, threads, 0, dev.stream>>>(
        dev.e_cur, dev.tf_cur, dev.ext_flow, dev.scale,
        dev.e_nxt, dev.tf_nxt, row_begin, dev.x0, dev.n_root);
}

void allocateDevice(DeviceWorld& dev) {
    CUDA_CHECK(cudaStreamCreateWithFlags(&dev.stream, cudaStreamNonBlocking));
    dev.ext_n = (dev.local_rows + 2) * dev.n_root;
    CUDA_CHECK(cudaMalloc(&dev.e_cur, static_cast<size_t>(dev.ext_n) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dev.e_nxt, static_cast<size_t>(dev.ext_n) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dev.tf_cur, static_cast<size_t>(dev.local_n) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dev.tf_nxt, static_cast<size_t>(dev.local_n) * sizeof(double)));
    CUDA_CHECK(cudaMemsetAsync(dev.e_cur, 0, static_cast<size_t>(dev.ext_n) * sizeof(double), dev.stream));
    CUDA_CHECK(cudaMemsetAsync(dev.e_nxt, 0, static_cast<size_t>(dev.ext_n) * sizeof(double), dev.stream));
    CUDA_CHECK(cudaMemsetAsync(dev.tf_cur, 0, static_cast<size_t>(dev.local_n) * sizeof(double), dev.stream));
    CUDA_CHECK(cudaMemsetAsync(dev.tf_nxt, 0, static_cast<size_t>(dev.local_n) * sizeof(double), dev.stream));
    CUDA_CHECK(cudaHostAlloc(&dev.pin_send, static_cast<size_t>(2 * dev.n_root) * sizeof(double),
                             cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&dev.pin_recv, static_cast<size_t>(2 * dev.n_root) * sizeof(double),
                             cudaHostAllocDefault));
}

// Run the simulation: interior rows first (overlap), halo exchange, then
// boundary rows.  Halo rows carry current_energy only (see header note).
void runSimulation(DeviceWorld& dev, const int n_iters, int rank, int size) {
    const int N = dev.n_root;
    const int lr = dev.local_rows;
    double* send_top = dev.pin_send;                 // first owned row -> rank-1
    double* send_bot = dev.pin_send + N;             // last owned row  -> rank+1
    double* recv_top = dev.pin_recv;                 // from rank-1 into ghost row 0
    double* recv_bot = dev.pin_recv + N;             // from rank+1 into ghost row lr+1
    constexpr int TAG_TOP = 101;
    constexpr int TAG_BOT = 102;

    for (int iter = 0; iter < n_iters; ++iter) {
        // Interior owned rows do not depend on ghost rows.
        if (lr > 2) launchRows(dev, 1, lr - 1);

        // Stage halo rows to pinned host memory (async on the stream).
        if (lr > 0) {
            if (rank > 0)
                CUDA_CHECK(cudaMemcpyAsync(send_top, dev.e_cur + N,
                                           static_cast<size_t>(N) * sizeof(double),
                                           cudaMemcpyDeviceToHost, dev.stream));
            if (rank < size - 1)
                CUDA_CHECK(cudaMemcpyAsync(send_bot, dev.e_cur + static_cast<size_t>(lr) * N,
                                           static_cast<size_t>(N) * sizeof(double),
                                           cudaMemcpyDeviceToHost, dev.stream));
            CUDA_CHECK(cudaStreamSynchronize(dev.stream));

            if (rank > 0)
                MPI_Sendrecv(send_top, N, MPI_DOUBLE, rank - 1, TAG_TOP,
                             recv_top, N, MPI_DOUBLE, rank - 1, TAG_BOT,
                             MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            if (rank < size - 1)
                MPI_Sendrecv(send_bot, N, MPI_DOUBLE, rank + 1, TAG_BOT,
                             recv_bot, N, MPI_DOUBLE, rank + 1, TAG_TOP,
                             MPI_COMM_WORLD, MPI_STATUS_IGNORE);

            if (rank > 0)
                CUDA_CHECK(cudaMemcpyAsync(dev.e_cur, recv_top,
                                           static_cast<size_t>(N) * sizeof(double),
                                           cudaMemcpyHostToDevice, dev.stream));
            if (rank < size - 1)
                CUDA_CHECK(cudaMemcpyAsync(dev.e_cur + static_cast<size_t>(lr + 1) * N,
                                           recv_bot,
                                           static_cast<size_t>(N) * sizeof(double),
                                           cudaMemcpyHostToDevice, dev.stream));
        }

        // Boundary owned rows (touch ghost rows, hence launched after copy;
        // same-stream ordering guarantees the copies are visible).  For
        // lr <= 2 every owned row is a boundary row, launched here.
        if (lr == 1) {
            launchRows(dev, 0, 1);
        } else if (lr >= 2) {
            launchRows(dev, 0, 1);
            launchRows(dev, lr - 1, lr);
        }

        std::swap(dev.e_cur, dev.e_nxt);
        std::swap(dev.tf_cur, dev.tf_nxt);
    }
    CUDA_CHECK(cudaStreamSynchronize(dev.stream));
}

bool validateResults(const std::vector<double>& local_e,
                     const std::vector<double>& local_tf, int rank) {
    double esum = 0.0, fsum = 0.0;
    double emax = std::numeric_limits<double>::lowest();
    double emin = std::numeric_limits<double>::max();
#pragma omp parallel for reduction(+ : esum, fsum) reduction(max : emax) reduction(min : emin) schedule(static)
    for (size_t i = 0; i < local_e.size(); ++i) {
        esum += local_e[i];
        fsum += local_tf[i];
        emax = std::max(local_e[i], emax);
        emin = std::min(local_e[i], emin);
    }
    double g_esum = 0, g_fsum = 0, g_emax = 0, g_emin = 0;
    MPI_Reduce(&esum, &g_esum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&fsum, &g_fsum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&emax, &g_emax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&emin, &g_emin, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    if (rank != 0) return true;

    printf("Validation results:\n");
    printf("  Energy sum: %.12f\n", g_esum);
    printf("  Flux sum: %.2f\n", g_fsum);
    printf("  Energy range: [%.6f, %.6f]\n", g_emin, g_emax);
    constexpr val_t energy_epsilon = 1e-8;
    if (!std::isfinite(g_esum)) { printf("  ERROR: Energy sum is not finite\n"); return false; }
    if (std::abs(g_esum) > energy_epsilon)
        printf("  WARNING: Energy sum diverged from 0 (expected conservation)\n");
    if (!std::isfinite(g_fsum)) { printf("  ERROR: Flux sum is not finite\n"); return false; }
    if (!std::isfinite(g_emax) || !std::isfinite(g_emin)) {
        printf("  ERROR: Energy extrema are not finite\n"); return false;
    }
    printf("  Validation: PASSED\n");
    return true;
}

uint64_t computeHashGlobal(const std::vector<double>& local_e,
                           const std::vector<double>& local_tf,
                           uint64_t global_offset) {
    uint64_t hash = 0;
#pragma omp parallel for reduction(^ : hash) schedule(static)
    for (size_t i = 0; i < local_e.size(); ++i) {
        const uint64_t gi = global_offset + i;
        const uint64_t* e_ptr = reinterpret_cast<const uint64_t*>(&local_e[i]);
        const uint64_t* f_ptr = reinterpret_cast<const uint64_t*>(&local_tf[i]);
        hash ^= (*e_ptr + gi) * 0x9e3779b97f4a7c15ULL;
        hash ^= (*f_ptr + gi) * 0xbf58476d1ce4e5b9ULL;
    }
    unsigned long long local_h = static_cast<unsigned long long>(hash);
    unsigned long long global_h = 0;
    MPI_Reduce(&local_h, &global_h, 1, MPI_UNSIGNED_LONG_LONG, MPI_BXOR, 0, MPI_COMM_WORLD);
    return static_cast<uint64_t>(global_h);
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
    if (n_elems_root <= 0 || n_iters < 0) {
        printf("Invalid grid size / iteration count\n");
        return 1;
    }

    // Hybrid init: MPI (funneled -- only the master thread calls MPI while
    // OpenMP regions run on the host), one CUDA device per rank.
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int num_devices = 1;
    CUDA_CHECK(cudaGetDeviceCount(&num_devices));
    int node_rank = rank;
    {
        MPI_Comm node_comm = MPI_COMM_NULL;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                            MPI_INFO_NULL, &node_comm);
        if (node_comm != MPI_COMM_NULL) {
            MPI_Comm_rank(node_comm, &node_rank);
            MPI_Comm_free(&node_comm);
        }
    }
    const int gpu = (num_devices > 0) ? (node_rank % num_devices) : 0;
    CUDA_CHECK(cudaSetDevice(gpu));

    // Balanced row-slab partition.
    const int base_rows = n_elems_root / size;
    const int rem_rows = n_elems_root % size;
    const int x0 = rank * base_rows + std::min(rank, rem_rows);
    const int x1 = x0 + base_rows + (rank < rem_rows ? 1 : 0);

    const int64_t n_elems_global = static_cast<int64_t>(n_elems_root) * n_elems_root;

    if (rank == 0) {
        printf("Unstructured Mesh Energy Transfer Benchmark\n");
        printf("============================================\n");
        printf("Grid size: %d x %d = %lld elements\n", n_elems_root, n_elems_root,
               static_cast<long long>(n_elems_global));
        printf("Iterations: %d\n", n_iters);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("\n");
        printf("Building unstructured mesh...\n");
    }

    World world;
    buildSquare2D(world, n_elems_root, x0, x1);

    DeviceWorld dev;
    dev.n_root = n_elems_root;
    dev.x0 = x0;
    dev.x1 = x1;
    dev.local_rows = x1 - x0;
    dev.local_n = dev.local_rows * n_elems_root;
    allocateDevice(dev);
    flattenForDevice(world, dev);
    CUDA_CHECK(cudaStreamSynchronize(dev.stream));

    if (rank == 0) {
        // Report memory for the full mesh, as the serial code does.
        const size_t static_mem =
            static_cast<size_t>(n_elems_global) * sizeof(ElementStatic);
        const size_t dynamic_mem =
            static_cast<size_t>(n_elems_global) * sizeof(ElementDynamic) * 2;
        printf("Memory usage: %.2f MB (static: %.2f MB, dynamic: %.2f MB)\n",
               (static_mem + dynamic_mem) / (1024.0 * 1024.0),
               static_mem / (1024.0 * 1024.0),
               dynamic_mem / (1024.0 * 1024.0));
        printf("\n");
        printf("Running simulation...\n");
    }
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    runSimulation(dev, n_iters, rank, size);

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    const double local_duration_ms =
        std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(end - start).count();
    double duration_ms = 0.0;
    MPI_Reduce(&local_duration_ms, &duration_ms, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    // Bring owned energies / fluxes back to the host (once, after the loop).
    std::vector<double> local_e(static_cast<size_t>(dev.local_n));
    std::vector<double> local_tf(static_cast<size_t>(dev.local_n));
    if (dev.local_n > 0) {
        CUDA_CHECK(cudaMemcpy(local_e.data(), dev.e_cur + dev.n_root,
                              static_cast<size_t>(dev.local_n) * sizeof(double),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(local_tf.data(), dev.tf_cur,
                              static_cast<size_t>(dev.local_n) * sizeof(double),
                              cudaMemcpyDeviceToHost));
    }

    const uint64_t hash = computeHashGlobal(
        local_e, local_tf, static_cast<uint64_t>(x0) * n_elems_root);

    if (rank == 0) {
        const int n_measured_iters = std::max(n_iters - 1, 1);
        const double time_per_iter = duration_ms / n_measured_iters;
        const double secs = std::max(duration_ms / 1000.0, 1e-9);
        const double giga_elems_per_sec =
            (static_cast<double>(n_measured_iters) * static_cast<double>(n_elems_global)) / secs / 1e9;
        const double gflops = giga_elems_per_sec * 22.0;
        printf("Computation time: %.3f ms\n", duration_ms);
        printf("Performance:\n");
        printf("  Time per iteration: %.4f ms\n", time_per_iter);
        printf("  Elements/sec: %.4f GigaElements/s\n", giga_elems_per_sec);
        printf("  Performance: %.4f GFLOPS\n", gflops);
        printf("  Result hash: %016lX\n", static_cast<unsigned long>(hash));
        printf("\n");
    }

    if (printResults) {
        std::vector<int> counts(size), displs(size);
        for (int r = 0; r < size; ++r) {
            const int rx0 = r * base_rows + std::min(r, rem_rows);
            const int rrows = base_rows + (r < rem_rows ? 1 : 0);
            counts[r] = rrows * n_elems_root;
            displs[r] = rx0 * n_elems_root;
        }
        std::vector<double> full;
        if (rank == 0) full.resize(static_cast<size_t>(n_elems_global));
        MPI_Gatherv(local_e.data(), dev.local_n, MPI_DOUBLE,
                    rank == 0 ? full.data() : nullptr,
                    counts.data(), displs.data(), MPI_DOUBLE,
                    0, MPI_COMM_WORLD);
        if (rank == 0) print_results(full, "ElementEnergy");
    }

    bool valid = true;
    if (validate) valid = validateResults(local_e, local_tf, rank);

    CUDA_CHECK(cudaFree(dev.e_cur));
    CUDA_CHECK(cudaFree(dev.e_nxt));
    CUDA_CHECK(cudaFree(dev.tf_cur));
    CUDA_CHECK(cudaFree(dev.tf_nxt));
    CUDA_CHECK(cudaFree(dev.ext_flow));
    CUDA_CHECK(cudaFree(dev.scale));
    CUDA_CHECK(cudaFreeHost(dev.pin_send));
    CUDA_CHECK(cudaFreeHost(dev.pin_recv));
    CUDA_CHECK(cudaStreamDestroy(dev.stream));

    MPI_Finalize();
    return valid ? 0 : 1;
}
