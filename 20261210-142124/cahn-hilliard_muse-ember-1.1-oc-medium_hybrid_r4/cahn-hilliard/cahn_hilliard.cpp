// Hybrid MPI + OpenMP + CUDA Cahn-Hilliard benchmark.
//
// Parallelisation strategy (unconditional):
//   * MPI    -- domain decomposition over z-slabs across ranks, halo
//               exchange of one ghost plane on each slab face per step.
//   * CUDA   -- both stencil sweeps (chemical potential and the
//               concentration update, each a 7-point Laplacian) run as
//               grid-wide kernels on one GPU per MPI rank.  All fields
//               stay resident on the device for the whole time loop;
//               only ghost planes transit through pinned host buffers.
//   * OpenMP -- host-side work: pseudo-random initialisation and the
//               validation reductions are parallelised over the cores
//               assigned to each rank (cores-per-rank honours
//               OMP_NUM_THREADS, otherwise the machine core count is
//               divided by the ranks per node).
//
// Overlap: each sweep first computes the slab interior (planes whose
// stencil needs no ghost data) on the compute stream while, on a second
// copy stream, the edge planes are packed through pinned buffers and
// exchanged with MPI.  Boundary planes are computed after an event
// signals that the ghost planes are resident on the device.
//
// Semantics are identical to the original serial code: same physical
// parameters, same double-precision arithmetic and expression order,
// same clamped (replicated-edge) boundary conditions -- in x/y applied
// in-kernel, in z supplied by the halo exchange (replicated edge plane
// at the global boundaries) -- and the same pseudo-random initial field
// indexed by the global linear id.  Decomposition is over z only, so
// every rank's local planes are contiguous and halos are single planes.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>

#include "../common/results_output.hpp"

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                    \
                         cudaGetErrorString(err_), __FILE__, __LINE__);        \
            std::abort();                                                       \
        }                                                                       \
    } while (0)

// ---------------------------------------------------------------------------
// Device kernels
// ---------------------------------------------------------------------------
// Padded layout per rank: nx * ny * (nz_local + 2).  Interior planes are
// z = 1 .. nz_local; planes 0 and nz_local+1 are ghost planes.  The z0
// argument gives the first padded plane computed by a launch, so one
// kernel serves both the interior and the boundary-plane launches.

__device__ __forceinline__ double laplacian7(const double* __restrict__ f,
                                              int x, int y, int z,
                                              int nx, int ny,
                                              double inv_dx2, double inv_dy2,
                                              double inv_dz2) {
    const int xp = (x < nx - 1) ? x + 1 : x;
    const int yp = (y < ny - 1) ? y + 1 : y;
    const int xn = (x > 0) ? x - 1 : 0;
    const int yn = (y > 0) ? y - 1 : 0;
    const int plane = nx * ny;
    const int idx = z * plane + y * nx + x;

    const double cxx = (f[z * plane + y * nx + xp] + f[z * plane + y * nx + xn] -
                        2.0 * f[idx]) * inv_dx2;
    const double cyy = (f[z * plane + yp * nx + x] + f[z * plane + yn * nx + x] -
                        2.0 * f[idx]) * inv_dy2;
    const double czz = (f[(z + 1) * plane + y * nx + x] +
                        f[(z - 1) * plane + y * nx + x] -
                        2.0 * f[idx]) * inv_dz2;
    return cxx + cyy + czz;
}

__global__ void __launch_bounds__(256)
chemicalPotentialKernel(const double* __restrict__ c, double* __restrict__ mu,
                        int nx, int ny, int z0,
                        double inv_dx2, double inv_dy2, double inv_dz2,
                        double gamma, double e_AA, double e_BB, double e_AB) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = z0 + blockIdx.z * blockDim.z + threadIdx.z;
    if (x >= nx || y >= ny) return;

    const int idx = z * (nx * ny) + y * nx + x;
    const double cv = c[idx];
    mu[idx] = 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB)
             + 3.0 * cv + cv * cv * cv
             - gamma * laplacian7(c, x, y, z, nx, ny, inv_dx2, inv_dy2, inv_dz2);
}

__global__ void __launch_bounds__(256)
updateKernel(double* __restrict__ cnew, const double* __restrict__ cold,
             const double* __restrict__ mu,
             int nx, int ny, int z0,
             double coeff, double inv_dx2, double inv_dy2, double inv_dz2) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = z0 + blockIdx.z * blockDim.z + threadIdx.z;
    if (x >= nx || y >= ny) return;

    const int idx = z * (nx * ny) + y * nx + x;
    cnew[idx] = cold[idx] + coeff *
                laplacian7(mu, x, y, z, nx, ny, inv_dx2, inv_dy2, inv_dz2);
}

// ---------------------------------------------------------------------------
// Halo exchange (one ghost plane per z face) through pinned staging buffers.
// packEdges/unpackEdges run on the copy stream so they overlap the
// interior stencil work on the compute stream; the MPI transfer itself
// runs on the host between the two.
// ---------------------------------------------------------------------------
struct HaloBuffers {
    double* send_lo = nullptr;   // first interior plane  -> prev rank
    double* send_hi = nullptr;   // last  interior plane  -> next rank
    double* recv_lo = nullptr;   // plane from prev       -> ghost plane 0
    double* recv_hi = nullptr;   // plane from next       -> ghost plane nz+1
};

static void packEdges(const double* d_field, cudaStream_t stream,
                      int subrank, int subsize, size_t plane_elems,
                      size_t nz_local, const HaloBuffers& hb) {
    const size_t bytes = plane_elems * sizeof(double);
    const bool has_prev = subrank > 0;
    const bool has_next = subrank < subsize - 1;

    // Global boundaries use clamped (replicated edge) ghosts -- on device.
    if (!has_prev)
        CUDA_CHECK(cudaMemcpyAsync(const_cast<double*>(d_field),
                                   d_field + plane_elems, bytes,
                                   cudaMemcpyDeviceToDevice, stream));
    if (!has_next)
        CUDA_CHECK(cudaMemcpyAsync(const_cast<double*>(d_field) +
                                       plane_elems * (nz_local + 1),
                                   d_field + plane_elems * nz_local, bytes,
                                   cudaMemcpyDeviceToDevice, stream));

    if (has_prev)
        CUDA_CHECK(cudaMemcpyAsync(hb.send_lo, d_field + plane_elems, bytes,
                                   cudaMemcpyDeviceToHost, stream));
    if (has_next)
        CUDA_CHECK(cudaMemcpyAsync(hb.send_hi, d_field + plane_elems * nz_local,
                                   bytes, cudaMemcpyDeviceToHost, stream));
}

static void mpiExchange(MPI_Comm comm, int subrank, int subsize,
                        size_t plane_elems, const HaloBuffers& hb) {
    const bool has_prev = subrank > 0;
    const bool has_next = subrank < subsize - 1;
    // Non-blocking exchange with both neighbours (tags: 101 = low plane,
    // 102 = high plane, seen from the sender's perspective).
    MPI_Request reqs[4];
    int nreq = 0;
    if (has_prev) {
        MPI_Irecv(hb.recv_lo, (int)plane_elems, MPI_DOUBLE, subrank - 1, 102,
                  comm, &reqs[nreq++]);
        MPI_Isend(hb.send_lo, (int)plane_elems, MPI_DOUBLE, subrank - 1, 101,
                  comm, &reqs[nreq++]);
    }
    if (has_next) {
        MPI_Irecv(hb.recv_hi, (int)plane_elems, MPI_DOUBLE, subrank + 1, 101,
                  comm, &reqs[nreq++]);
        MPI_Isend(hb.send_hi, (int)plane_elems, MPI_DOUBLE, subrank + 1, 102,
                  comm, &reqs[nreq++]);
    }
    if (nreq > 0) MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
}

static void unpackEdges(double* d_field, cudaStream_t stream,
                        int subrank, int subsize, size_t plane_elems,
                        size_t nz_local, const HaloBuffers& hb) {
    const size_t bytes = plane_elems * sizeof(double);
    const bool has_prev = subrank > 0;
    const bool has_next = subrank < subsize - 1;
    if (has_prev)
        CUDA_CHECK(cudaMemcpyAsync(d_field, hb.recv_lo, bytes,
                                   cudaMemcpyHostToDevice, stream));
    if (has_next)
        CUDA_CHECK(cudaMemcpyAsync(d_field + plane_elems * (nz_local + 1),
                                   hb.recv_hi, bytes,
                                   cudaMemcpyHostToDevice, stream));
}

// ---------------------------------------------------------------------------
// Host-side initialisation (OpenMP): identical pseudo-random field, indexed
// by the global linear id, as the serial code.
// ---------------------------------------------------------------------------
static void initializeLocal(double* c_local, size_t nx, size_t ny,
                            size_t nz_local, size_t z_start, size_t vol) {
    const size_t plane = nx * ny;
#pragma omp parallel for collapse(2) schedule(static)
    for (size_t z = 0; z < nz_local; ++z) {
        for (size_t y = 0; y < ny; ++y) {
            for (size_t x = 0; x < nx; ++x) {
                const size_t linear_id = (z_start + z) * plane + y * nx + x;
                const double pseudo =
                    ((((linear_id + 1) * 1299709) % vol) /
                     static_cast<double>(vol));
                c_local[z * plane + y * nx + x] = -1.0 + 2.0 * pseudo;
            }
        }
    }
}

static bool validateResult(const std::vector<double>& c) {
    double minVal = c.empty() ? 0.0 : c[0];
    double maxVal = c.empty() ? 0.0 : c[0];
    bool bad = false;
#pragma omp parallel for reduction(min : minVal) reduction(max : maxVal) \
    reduction(|| : bad) schedule(static)
    for (size_t i = 0; i < c.size(); ++i) {
        const double val = c[i];
        if (std::isnan(val) || std::isinf(val)) bad = true;
        minVal = std::min(minVal, val);
        maxVal = std::max(maxVal, val);
    }
    if (bad) {
        printf("Validation failed: found NaN or Inf value\n");
        return false;
    }
    printf("Concentration range: [%.6f, %.6f]\n", minVal, maxVal);
    if (maxVal > 10.0 || minVal < -10.0) {
        printf("Validation failed: values out of expected range\n");
        return false;
    }
    return true;
}

static void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -x <num>     Grid size in X dimension (default: 64)\n");
    printf("  -y <num>     Grid size in Y dimension (default: same as X)\n");
    printf("  -z <num>     Grid size in Z dimension (default: same as X)\n");
    printf("  -i <num>     Number of time steps (default: 20)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int world_rank = 0, world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    const bool is_root = (world_rank == 0);

    size_t nx = 64;
    size_t ny = 0;
    size_t nz = 0;
    int iterations = 20;
    bool validate = false;
    bool printResults = false;
    bool args_ok = true;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-x") == 0 && i + 1 < argc) {
            nx = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-y") == 0 && i + 1 < argc) {
            ny = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-z") == 0 && i + 1 < argc) {
            nz = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) {
            iterations = atoi(argv[++i]);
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
            args_ok = false;
            break;
        }
    }
    if (!args_ok) {
        MPI_Finalize();
        return 1;
    }

    if (ny == 0) ny = nx;
    if (nz == 0) nz = nx;

    // Active ranks: at most one z-plane per rank.
    const int eff_size = std::min(world_size, (int)nz);
    MPI_Comm subcomm = MPI_COMM_NULL;
    MPI_Comm_split(MPI_COMM_WORLD, (world_rank < eff_size) ? 0 : 1, world_rank,
                   &subcomm);

    // One GPU per rank: local rank within the node picks the device.
    // (Created by every rank, including inactive ones, before they wait
    // at the final world barrier below.)
    MPI_Comm nodecomm = MPI_COMM_NULL;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, world_rank,
                        MPI_INFO_NULL, &nodecomm);
    if (world_rank >= eff_size) {
        MPI_Barrier(MPI_COMM_WORLD);
        MPI_Comm_free(&nodecomm);
        MPI_Comm_free(&subcomm);
        MPI_Finalize();
        return 0;
    }
    int subrank = 0, subsize = eff_size;
    MPI_Comm_rank(subcomm, &subrank);
    MPI_Comm_size(subcomm, &subsize);
    int node_rank = 0, node_size = 1;
    MPI_Comm_rank(nodecomm, &node_rank);
    MPI_Comm_size(nodecomm, &node_size);

    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count <= 0) {
        if (is_root) std::fprintf(stderr, "No CUDA device available\n");
        MPI_Barrier(MPI_COMM_WORLD);  // release any inactive ranks
        MPI_Finalize();
        return 1;
    }
    CUDA_CHECK(cudaSetDevice(node_rank % device_count));

    // OpenMP team size: honour OMP_NUM_THREADS if set, else share the
    // node's cores evenly among the ranks placed on it.
    if (!std::getenv("OMP_NUM_THREADS")) {
        int threads = std::max(1, omp_get_num_procs() / std::max(1, node_size));
        omp_set_num_threads(threads);
    }

    const size_t base_z = nz / (size_t)subsize;
    const size_t rem_z = nz % (size_t)subsize;
    const size_t nz_local = base_z + ((size_t)subrank < rem_z ? 1 : 0);
    const size_t z_start = (size_t)subrank * base_z +
                           std::min<size_t>((size_t)subrank, rem_z);
    const size_t plane_elems = nx * ny;
    const size_t padded_elems = plane_elems * (nz_local + 2);
    const size_t vol = nx * ny * nz;

    if (is_root) {
        printf("Cahn-Hilliard Phase Separation Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Time steps: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Physical parameters (unchanged from the serial code).
    const double dx = 1.0, dy = 1.0, dz = 1.0;
    const double dt = 0.01;
    const double e_AA = -(2.0 / 9.0);
    const double e_BB = -(2.0 / 9.0);
    const double e_AB = (2.0 / 9.0);
    const double gamma = 0.5;
    const double D = 1.0;
    const double inv_dx2 = 1.0 / (dx * dx);
    const double inv_dy2 = 1.0 / (dy * dy);
    const double inv_dz2 = 1.0 / (dz * dz);
    const double coeff = dt * D;

    cudaStream_t compute_stream, copy_stream;
    CUDA_CHECK(cudaStreamCreate(&compute_stream));
    CUDA_CHECK(cudaStreamCreate(&copy_stream));
    cudaEvent_t ev_ready, ev_ghosts_ready;
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_ready, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_ghosts_ready,
                                        cudaEventDisableTiming));

    double *d_cold = nullptr, *d_cnew = nullptr, *d_mu = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cold, padded_elems * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_cnew, padded_elems * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_mu, padded_elems * sizeof(double)));

    HaloBuffers hb;
    const size_t hb_bytes = plane_elems * sizeof(double);
    CUDA_CHECK(cudaMallocHost(&hb.send_lo, hb_bytes));
    CUDA_CHECK(cudaMallocHost(&hb.send_hi, hb_bytes));
    CUDA_CHECK(cudaMallocHost(&hb.recv_lo, hb_bytes));
    CUDA_CHECK(cudaMallocHost(&hb.recv_hi, hb_bytes));

    if (is_root) printf("Initializing concentration field...\n");
    {
        std::vector<double> host_local(plane_elems * nz_local);
        initializeLocal(host_local.data(), nx, ny, nz_local, z_start, vol);
        CUDA_CHECK(cudaMemcpyAsync(d_cold + plane_elems, host_local.data(),
                                   plane_elems * nz_local * sizeof(double),
                                   cudaMemcpyHostToDevice, compute_stream));
        CUDA_CHECK(cudaStreamSynchronize(compute_stream));
    }

    if (is_root) printf("Running Cahn-Hilliard simulation...\n");
    MPI_Barrier(subcomm);
    const auto start = std::chrono::high_resolution_clock::now();

    const dim3 block(32, 8, 1);
    const unsigned grid_x = (unsigned)((nx + block.x - 1) / block.x);
    const unsigned grid_y = (unsigned)((ny + block.y - 1) / block.y);
    const int interior_count = (nz_local > 2) ? (int)(nz_local - 2) : 0;

    auto launch_mu = [&](int z0, int zcount) {
        if (zcount <= 0) return;
        const dim3 grid(grid_x, grid_y, (unsigned)zcount);
        chemicalPotentialKernel<<<grid, block, 0, compute_stream>>>(
            d_cold, d_mu, (int)nx, (int)ny, z0, inv_dx2, inv_dy2, inv_dz2,
            gamma, e_AA, e_BB, e_AB);
    };
    auto launch_update = [&](int z0, int zcount) {
        if (zcount <= 0) return;
        const dim3 grid(grid_x, grid_y, (unsigned)zcount);
        updateKernel<<<grid, block, 0, compute_stream>>>(
            d_cnew, d_cold, d_mu, (int)nx, (int)ny, z0, coeff, inv_dx2,
            inv_dy2, inv_dz2);
    };

    for (int t = 0; t < iterations; ++t) {
        // --- Chemical potential ---------------------------------------
        // Interior planes need no ghost data.  Record readiness of the
        // previous step on the compute stream, launch the interior,
        // and pack/exchange the c halos on the copy stream meanwhile.
        CUDA_CHECK(cudaEventRecord(ev_ready, compute_stream));
        launch_mu(2, interior_count);
        CUDA_CHECK(cudaStreamWaitEvent(copy_stream, ev_ready));
        packEdges(d_cold, copy_stream, subrank, subsize, plane_elems,
                  nz_local, hb);
        CUDA_CHECK(cudaStreamSynchronize(copy_stream));
        mpiExchange(subcomm, subrank, subsize, plane_elems, hb);
        unpackEdges(d_cold, copy_stream, subrank, subsize, plane_elems,
                    nz_local, hb);
        CUDA_CHECK(cudaEventRecord(ev_ghosts_ready, copy_stream));
        CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_ghosts_ready));
        launch_mu(1, 1);
        if (nz_local > 1) launch_mu((int)nz_local, 1);

        // --- Concentration update -------------------------------------
        // mu edge planes are ready once the (already enqueued) boundary
        // mu kernels finish; signal that before launching the interior
        // update so the halo pack overlaps it.
        CUDA_CHECK(cudaEventRecord(ev_ready, compute_stream));
        launch_update(2, interior_count);
        CUDA_CHECK(cudaStreamWaitEvent(copy_stream, ev_ready));
        packEdges(d_mu, copy_stream, subrank, subsize, plane_elems, nz_local,
                  hb);
        CUDA_CHECK(cudaStreamSynchronize(copy_stream));
        mpiExchange(subcomm, subrank, subsize, plane_elems, hb);
        unpackEdges(d_mu, copy_stream, subrank, subsize, plane_elems,
                    nz_local, hb);
        CUDA_CHECK(cudaEventRecord(ev_ghosts_ready, copy_stream));
        CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_ghosts_ready));
        launch_update(1, 1);
        if (nz_local > 1) launch_update((int)nz_local, 1);

        std::swap(d_cold, d_cnew);
    }

    CUDA_CHECK(cudaStreamSynchronize(compute_stream));
    CUDA_CHECK(cudaStreamSynchronize(copy_stream));
    MPI_Barrier(subcomm);
    const auto end = std::chrono::high_resolution_clock::now();
    const double local_elapsed_s =
        std::chrono::duration<double>(end - start).count();
    double elapsed_s = 0.0;
    MPI_Reduce(&local_elapsed_s, &elapsed_s, 1, MPI_DOUBLE, MPI_MAX, 0, subcomm);
    const long elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::duration<double>(elapsed_s)).count();

    // Assemble the full field on rank 0 (original global order) when the
    // result is requested; this also keeps print_results identical.
    std::vector<double> full;
    if (printResults || validate) {
        std::vector<double> host_local(plane_elems * nz_local);
        CUDA_CHECK(cudaMemcpy(host_local.data(), d_cold + plane_elems,
                              plane_elems * nz_local * sizeof(double),
                              cudaMemcpyDeviceToHost));
        std::vector<int> recvcounts(subsize), displs(subsize);
        for (int r = 0; r < subsize; ++r) {
            const size_t nzr = base_z + ((size_t)r < rem_z ? 1 : 0);
            const size_t zr = (size_t)r * base_z + std::min<size_t>((size_t)r, rem_z);
            recvcounts[r] = (int)(plane_elems * nzr);
            displs[r] = (int)(plane_elems * zr);
        }
        if (is_root) full.resize(vol);
        MPI_Gatherv(host_local.data(), (int)host_local.size(), MPI_DOUBLE,
                    is_root ? full.data() : nullptr, recvcounts.data(),
                    displs.data(), MPI_DOUBLE, 0, subcomm);
    }

    if (is_root) {
        printf("Computation time: %ld ms\n", elapsed_ms);
        const double cell_updates = (double)vol * iterations;
        const double mcups = (elapsed_s > 0.0)
                                 ? cell_updates / elapsed_s / 1e6
                                 : 0.0;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
    }

    CUDA_CHECK(cudaFreeHost(hb.send_lo));
    CUDA_CHECK(cudaFreeHost(hb.send_hi));
    CUDA_CHECK(cudaFreeHost(hb.recv_lo));
    CUDA_CHECK(cudaFreeHost(hb.recv_hi));
    CUDA_CHECK(cudaFree(d_cold));
    CUDA_CHECK(cudaFree(d_cnew));
    CUDA_CHECK(cudaFree(d_mu));
    CUDA_CHECK(cudaEventDestroy(ev_ready));
    CUDA_CHECK(cudaEventDestroy(ev_ghosts_ready));
    CUDA_CHECK(cudaStreamDestroy(copy_stream));
    CUDA_CHECK(cudaStreamDestroy(compute_stream));
    // d_cold/d_cnew were swapped during the loop; both device pointers
    // are freed above regardless of which field is current.

    int rc = 0;
    if (is_root) {
        if (printResults) print_results(full, "Concentration");
        if (validate) {
            printf("Validating result...\n");
            if (validateResult(full)) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
                rc = 1;
            }
        }
    }
    MPI_Comm_free(&nodecomm);
    MPI_Comm_free(&subcomm);
    MPI_Barrier(MPI_COMM_WORLD);  // release any inactive ranks
    MPI_Finalize();
    return rc;
}
