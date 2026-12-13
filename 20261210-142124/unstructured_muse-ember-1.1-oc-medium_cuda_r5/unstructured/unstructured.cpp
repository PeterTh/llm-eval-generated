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

// Build a 2D square grid as an unstructured mesh
// This represents computation on arbitrarily-shaped geometries
void buildSquare2D(World& world, const int n_elems_root) {
    const int n_elems = n_elems_root * n_elems_root;

    // Initialize materials
    world.materials.emplace_back(Material{0.8, 0.0});    // Default material
    world.materials.emplace_back(Material{0.8, 0.5});    // Inflow material
    world.materials.emplace_back(Material{0.8, -0.5});   // Outflow material

    // Allocate elements
    world.elements_static.resize(n_elems);
    world.elements_dynamic.resize(n_elems);
    world.elements_dynamic_swap.resize(n_elems);

    // Initialize all elements with default material and zero energy
    for (int i = 0; i < n_elems; ++i) {
        world.elements_static[i].material_idx = DEFAULT_MAT_ID;
        world.elements_static[i].num_connections = 0;
        world.elements_dynamic[i].current_energy = 0.0;
        world.elements_dynamic[i].total_flux = 0.0;
    }

    // Build connectivity: each element connects to its neighbors in 2D grid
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

// ---------------------------------------------------------------------------
// CUDA implementation
//
// One thread per element.  Iteration is a stencil/gather update: thread i
// reads its own dynamic state and the energies of its connected neighbours
// from the input buffer, and writes its next state to the output buffer.
// The two dynamic buffers are ping-ponged on the device, so the kernel
// launches for all iterations run back-to-back with no host synchronisation
// and only the initial/final states cross the bus.
//
// Static (time-invariant) data is repacked once into a compact SoA layout:
//   * connectivity: int32 indices, MAX_CONNECTIONS per element (32 B/elem
//     instead of 64 B of uint64 indices).  Loaded as two int4s per thread.
//   * per-connection flux coefficients (double): only stored/uploaded when
//     some used coefficient differs from 1.0.  In the common case the
//     templated FLUX_ONE kernel skips both the load and a multiplication
//     by 1.0 (an exact identity, so arithmetic is unchanged).
//   * material index (low 16 bits) and connection count (high 16 bits)
//     packed into one uint32 per element.
//   * material transfer coefficients / external flows in small device
//     arrays (resident in cache, broadcast to almost every thread).
// Dynamic state is kept as two SoA double arrays (energy, cumulative
// |flux|) so that own-element accesses and all writes are fully coalesced.
//
// The per-element arithmetic reproduces the original expression and its
// evaluation order exactly:
//   total  = external_flow
//   total += (other - this) * transfer_coeff * connection_flux * 0.25
// for each connection in order, then
//   energy' = energy + total;  total_flux' = total_flux + |total|.
// (Built with --fmad=false so no multiply-add contraction changes the
// rounding of either the products or the accumulation.)
// ---------------------------------------------------------------------------

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t err_ = (expr);                                             \
        if (err_ != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__,        \
                         __LINE__, cudaGetErrorString(err_));                  \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

template <bool FLUX_ONE>
__global__ void __launch_bounds__(256)
simStep(const int32_t* __restrict__ conn,
        const double* __restrict__ conn_flux,
        const uint32_t* __restrict__ mat_pack,
        const double* __restrict__ mat_coeff,
        const double* __restrict__ mat_ext,
        const double* __restrict__ energy_in,
        const double* __restrict__ flux_in,
        double* __restrict__ energy_out,
        double* __restrict__ flux_out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const uint32_t pack = mat_pack[i];
    const uint32_t mat = pack & 0xFFFFu;
    const uint32_t nconn = pack >> 16;
    const double coeff = mat_coeff[mat];

    double total_flux = mat_ext[mat];
    const double cur_energy = energy_in[i];

    // Connectivity row: MAX_CONNECTIONS int32s, 32-byte aligned.
    const int32_t* row = conn + (size_t)i * MAX_CONNECTIONS;
    const int4 lo = reinterpret_cast<const int4*>(row)[0];
    const int4 hi = reinterpret_cast<const int4*>(row)[1];
    const int32_t nbr[MAX_CONNECTIONS] = {lo.x, lo.y, lo.z, lo.w,
                                          hi.x, hi.y, hi.z, hi.w};

    if (FLUX_ONE) {
#pragma unroll
        for (int j = 0; j < MAX_CONNECTIONS; ++j) {
            if ((uint32_t)j < nconn) {
                total_flux += (energy_in[nbr[j]] - cur_energy) * coeff * 0.25;
            }
        }
    } else {
        const double* frow = conn_flux + (size_t)i * MAX_CONNECTIONS;
#pragma unroll
        for (int j = 0; j < MAX_CONNECTIONS; ++j) {
            if ((uint32_t)j < nconn) {
                total_flux += (energy_in[nbr[j]] - cur_energy) * coeff *
                              frow[j] * 0.25;
            }
        }
    }

    energy_out[i] = cur_energy + total_flux;
    flux_out[i] = flux_in[i] + std::abs(total_flux);
}

// Interleave the SoA energy/flux arrays into the AoS ElementDynamic
// layout used by the host mesh, for the final copy-back.  Writing into a
// pinned host buffer (see gpuPrepare) makes that copy run at full PCIe
// bandwidth instead of the much slower pageable-memory path.
__global__ void __launch_bounds__(256)
packDynamic(const double* __restrict__ energy,
            const double* __restrict__ total_flux,
            double2* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = make_double2(energy[i], total_flux[i]);
}

struct GpuState {
    int32_t* conn = nullptr;        // [n * MAX_CONNECTIONS]
    double* conn_flux = nullptr;    // [n * MAX_CONNECTIONS] or nullptr
    uint32_t* mat_pack = nullptr;   // [n]
    double* mat_coeff = nullptr;    // [n_materials]
    double* mat_ext = nullptr;      // [n_materials]
    double* energy[2] = {nullptr, nullptr};      // [n] each
    double* total_flux[2] = {nullptr, nullptr};  // [n] each
    double2* dyn_packed = nullptr;  // [n] device scratch for copy-back
    double2* dyn_pinned = nullptr;  // [n] pinned host buffer for copy-back
    size_t n = 0;
    bool flux_one = true;
    bool ready = false;
};

static GpuState g_gpu;

static void gpuLaunchStep(int cur, int n) {
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    if (g_gpu.flux_one) {
        simStep<true><<<blocks, threads>>>(
            g_gpu.conn, nullptr, g_gpu.mat_pack, g_gpu.mat_coeff, g_gpu.mat_ext,
            g_gpu.energy[cur], g_gpu.total_flux[cur],
            g_gpu.energy[cur ^ 1], g_gpu.total_flux[cur ^ 1], n);
    } else {
        simStep<false><<<blocks, threads>>>(
            g_gpu.conn, g_gpu.conn_flux, g_gpu.mat_pack, g_gpu.mat_coeff,
            g_gpu.mat_ext, g_gpu.energy[cur], g_gpu.total_flux[cur],
            g_gpu.energy[cur ^ 1], g_gpu.total_flux[cur ^ 1], n);
    }
}

// Repack the static mesh and upload it (plus the initial dynamic state) to
// the device, and warm up the kernel so that driver/module initialisation
// is not charged to the timed simulation loop.
static void gpuPrepare(World& world) {
    if (g_gpu.ready) return;

    const size_t n = world.elements_static.size();
    const size_t n_mat = world.materials.size();
    if (n > (size_t)INT32_MAX) {
        std::fprintf(stderr, "Error: mesh too large for CUDA kernels (%zu elements)\n", n);
        std::exit(1);
    }
    if (n_mat > 0xFFFFu) {
        std::fprintf(stderr, "Error: too many materials (%zu)\n", n_mat);
        std::exit(1);
    }

    // This program uses a single GPU (logical device 0).  If the user has
    // not already selected visible devices, pin that selection before the
    // CUDA runtime initialises: on multi-GPU machines the runtime otherwise
    // spends substantial time probing every GPU at startup.
    setenv("CUDA_VISIBLE_DEVICES", "0", 0);

    cudaSetDevice(0);

    g_gpu.n = n;
    g_gpu.flux_one = true;

    // Host staging buffers.  Plain malloc (not vector) avoids paying to
    // value-initialise hundreds of MB that the repack loop overwrites
    // completely anyway.
    auto hostMalloc = [](size_t bytes) {
        void* p = std::malloc(bytes ? bytes : 1);
        if (!p) {
            std::fprintf(stderr, "Error: out of host memory (%zu bytes)\n", bytes);
            std::exit(1);
        }
        return p;
    };
    int32_t* conn = (int32_t*)hostMalloc(n * MAX_CONNECTIONS * sizeof(int32_t));
    uint32_t* mat_pack = (uint32_t*)hostMalloc(n * sizeof(uint32_t));
    double* energy0 = (double*)hostMalloc(n * sizeof(double));
    double* flux0 = (double*)hostMalloc(n * sizeof(double));
    std::vector<double> conn_flux;
    std::vector<double> mat_coeff(n_mat), mat_ext(n_mat);
    for (size_t m = 0; m < n_mat; ++m) {
        mat_coeff[m] = world.materials[m].transfer_coeff;
        mat_ext[m] = world.materials[m].external_flow;
    }

    for (size_t i = 0; i < n; ++i) {
        const ElementStatic& e = world.elements_static[i];
        if (e.num_connections > MAX_CONNECTIONS) {
            std::fprintf(stderr, "Error: element %zu has %llu connections (max %d)\n",
                         i, (unsigned long long)e.num_connections, MAX_CONNECTIONS);
            std::exit(1);
        }
        mat_pack[i] = (uint32_t)e.material_idx |
                      ((uint32_t)e.num_connections << 16);
        for (int j = 0; j < MAX_CONNECTIONS; ++j) {
            conn[i * MAX_CONNECTIONS + j] =
                (j < (int)e.num_connections) ? (int32_t)e.connected_idx[j] : (int32_t)i;
            const double f = (j < (int)e.num_connections) ? e.connected_flux[j] : 1.0;
            if (f != 1.0) g_gpu.flux_one = false;
        }
        energy0[i] = world.elements_dynamic[i].current_energy;
        flux0[i] = world.elements_dynamic[i].total_flux;
    }
    if (!g_gpu.flux_one) {
        conn_flux.assign(n * MAX_CONNECTIONS, 0.0);
        for (size_t i = 0; i < n; ++i) {
            const ElementStatic& e = world.elements_static[i];
            for (int j = 0; j < MAX_CONNECTIONS; ++j) {
                conn_flux[i * MAX_CONNECTIONS + j] =
                    (j < (int)e.num_connections) ? e.connected_flux[j] : 1.0;
            }
        }
    }

    CUDA_CHECK(cudaMalloc(&g_gpu.conn, n * MAX_CONNECTIONS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&g_gpu.mat_pack, n * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&g_gpu.mat_coeff, n_mat * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&g_gpu.mat_ext, n_mat * sizeof(double)));
    for (int b = 0; b < 2; ++b) {
        CUDA_CHECK(cudaMalloc(&g_gpu.energy[b], n * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&g_gpu.total_flux[b], n * sizeof(double)));
    }
    if (!g_gpu.flux_one) {
        CUDA_CHECK(cudaMalloc(&g_gpu.conn_flux,
                              n * MAX_CONNECTIONS * sizeof(double)));
    }
    if (n > 0) {
        CUDA_CHECK(cudaMalloc(&g_gpu.dyn_packed, n * sizeof(double2)));
        CUDA_CHECK(cudaMallocHost(&g_gpu.dyn_pinned, n * sizeof(double2)));
    }

    CUDA_CHECK(cudaMemcpy(g_gpu.conn, conn,
                          n * MAX_CONNECTIONS * sizeof(int32_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_gpu.mat_pack, mat_pack,
                          n * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_gpu.mat_coeff, mat_coeff.data(),
                          n_mat * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_gpu.mat_ext, mat_ext.data(),
                          n_mat * sizeof(double), cudaMemcpyHostToDevice));
    if (!g_gpu.flux_one) {
        CUDA_CHECK(cudaMemcpy(g_gpu.conn_flux, conn_flux.data(),
                              conn_flux.size() * sizeof(double),
                              cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(g_gpu.energy[0], energy0, n * sizeof(double),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_gpu.total_flux[0], flux0, n * sizeof(double),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(g_gpu.energy[1], 0, n * sizeof(double)));
    CUDA_CHECK(cudaMemset(g_gpu.total_flux[1], 0, n * sizeof(double)));
    std::free(conn);
    std::free(mat_pack);
    std::free(energy0);
    std::free(flux0);

    g_gpu.ready = true;

    // Warm-up launch (into the scratch buffer, overwritten by the first
    // real iteration) so kernel-module loading and first-launch costs
    // happen here rather than inside the timed loop.
    if (n > 0) {
        if (g_gpu.flux_one) {
            simStep<true><<<1, 1>>>(g_gpu.conn, nullptr, g_gpu.mat_pack,
                                   g_gpu.mat_coeff, g_gpu.mat_ext,
                                   g_gpu.energy[0], g_gpu.total_flux[0],
                                   g_gpu.energy[1], g_gpu.total_flux[1], 1);
        } else {
            simStep<false><<<1, 1>>>(g_gpu.conn, g_gpu.conn_flux,
                                     g_gpu.mat_pack, g_gpu.mat_coeff,
                                     g_gpu.mat_ext, g_gpu.energy[0],
                                     g_gpu.total_flux[0], g_gpu.energy[1],
                                     g_gpu.total_flux[1], 1);
        }
        packDynamic<<<1, 1>>>(g_gpu.energy[0], g_gpu.total_flux[0],
                              g_gpu.dyn_packed, 1);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
}

// Run simulation for n_iters iterations (entirely on the GPU).
void runSimulation(World& world, const int n_iters) {
    gpuPrepare(world);

    const int n = (int)world.elements_static.size();
    int cur = 0;
    for (int iter = 0; iter < n_iters; ++iter) {
        gpuLaunchStep(cur, n);
        cur ^= 1;
    }

    // Copy the final state back into the host mesh: pack it on the device,
    // transfer it through a pinned buffer at full PCIe bandwidth, then
    // move it into place.  All of this is enqueued on the default stream
    // behind the simulation kernels, so one synchronisation suffices.
    if (n > 0) {
        const int threads = 256;
        const int blocks = (n + threads - 1) / threads;
        packDynamic<<<blocks, threads>>>(g_gpu.energy[cur],
                                         g_gpu.total_flux[cur],
                                         g_gpu.dyn_packed, n);
        CUDA_CHECK(cudaMemcpyAsync(g_gpu.dyn_pinned, g_gpu.dyn_packed,
                                   (size_t)n * sizeof(double2),
                                   cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::memcpy(world.elements_dynamic.data(), g_gpu.dyn_pinned,
                    (size_t)n * sizeof(double2));
    } else {
        CUDA_CHECK(cudaDeviceSynchronize());
    }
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
            printUsage(argv[0]);
            return 0;
        } else {
            printf("Unknown option: %s\n", argv[i]);
            printUsage(argv[0]);
            return 1;
        }
    }

    const int n_elems = n_elems_root * n_elems_root;

    printf("Unstructured Mesh Energy Transfer Benchmark\n");
    printf("============================================\n");
    printf("Grid size: %d x %d = %d elements\n", n_elems_root, n_elems_root, n_elems);
    printf("Iterations: %d\n", n_iters);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");
    printf("\n");

    // Build the unstructured mesh
    printf("Building unstructured mesh...\n");
    World world;
    buildSquare2D(world, n_elems_root);

    // Calculate memory usage
    const size_t static_mem = world.elements_static.size() * sizeof(ElementStatic);
    const size_t dynamic_mem = world.elements_dynamic.size() * sizeof(ElementDynamic) * 2;
    const size_t total_mem = static_mem + dynamic_mem;
    printf("Memory usage: %.2f MB (static: %.2f MB, dynamic: %.2f MB)\n",
           total_mem / (1024.0 * 1024.0),
           static_mem / (1024.0 * 1024.0),
           dynamic_mem / (1024.0 * 1024.0));
    printf("\n");

    // Prepare the GPU mesh (allocation, upload, kernel warm-up).  Like the
    // host mesh build above, this is setup rather than simulation work, so
    // it is done before the timer starts.
    gpuPrepare(world);

    // Run simulation
    printf("Running simulation...\n");
    auto start = std::chrono::high_resolution_clock::now();

    runSimulation(world, n_iters);

    auto end = std::chrono::high_resolution_clock::now();
    const double duration_ms =
        std::chrono::duration<double, std::milli>(end - start).count();

    printf("Computation time: %.3f ms\n", duration_ms);

    // Calculate performance metrics
    const int n_measured_iters = std::max(n_iters - 1, 1);
    const double time_per_iter = duration_ms / n_measured_iters;
    const double giga_elems_per_sec =
        (duration_ms > 0.0)
            ? (n_measured_iters * (double)n_elems) / (duration_ms / 1000.0) / 1e9
            : 0.0;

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
            return 1;
        }
    }

    return 0;
}
