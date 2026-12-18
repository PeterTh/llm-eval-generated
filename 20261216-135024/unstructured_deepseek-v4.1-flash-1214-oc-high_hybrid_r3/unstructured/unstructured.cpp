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

// Material properties resident in device constant memory
__constant__ val_t c_mat_transfer[3];
__constant__ val_t c_mat_external[3];

// GPU kernel implementing the synchronous mesh element update.
// Matches the original per-element connection ordering (+x, -x, +y, -y)
// and floating-point evaluation semantics.
__global__ void updateElementsKernel(
    const val_t* __restrict__ energy,
    const val_t* __restrict__ total_flux,
    val_t* __restrict__ energy_next,
    val_t* __restrict__ flux_next,
    const uint8_t* __restrict__ mat_idx,
    const val_t* __restrict__ top_halo,
    const val_t* __restrict__ bottom_halo,
    int n_rows,
    int n_cols,
    int global_r0,
    int global_n) {

    const int y = blockIdx.x * blockDim.x + threadIdx.x;
    const int lx = blockIdx.y * blockDim.y + threadIdx.y;
    if (y >= n_cols || lx >= n_rows) {
        return;
    }

    const size_t idx = static_cast<size_t>(lx) * n_cols + y;
    const int gx = global_r0 + lx;

    const uint8_t mat = mat_idx[idx];
    const val_t transfer = c_mat_transfer[mat];
    const val_t e = energy[idx];

    if (gx > 0 && gx + 1 < global_n && y > 0 && y + 1 < n_cols) {
        const val_t e_xp = (lx + 1 < n_rows) ? energy[idx + n_cols] : bottom_halo[y];
        const val_t e_xm = (lx > 0) ? energy[idx - n_cols] : top_halo[y];
        const val_t e_yp = energy[idx + 1];
        const val_t e_ym = energy[idx - 1];

        val_t total = c_mat_external[mat];
        val_t t;
        t = (e_xp - e) * transfer;
        total = total + t * 0.25;
        t = (e_xm - e) * transfer;
        total = total + t * 0.25;
        t = (e_yp - e) * transfer;
        total = total + t * 0.25;
        t = (e_ym - e) * transfer;
        total = total + t * 0.25;

        energy_next[idx] = e + total;
        flux_next[idx] = total_flux[idx] + fabs(total);
        return;
    }

    val_t total = c_mat_external[mat];

    const bool has_xp = (lx + 1 < n_rows) || (gx + 1 < global_n);
    const bool has_xm = (lx > 0) || (gx > 0);
    const bool has_yp = (y + 1 < n_cols);
    const bool has_ym = (y > 0);
    const int degree = static_cast<int>(has_xp) + static_cast<int>(has_xm) +
                       static_cast<int>(has_yp) + static_cast<int>(has_ym);

    int j = 0;
    auto add_neighbor = [&](val_t other) {
        const val_t t = (other - e) * transfer;
        if ((degree & 1) && (j == degree - 1)) {
            total = fma(t, 0.25, total);
        } else {
            total = total + t * 0.25;
        }
        ++j;
    };

    if (has_xp) {
        add_neighbor((lx + 1 < n_rows) ? energy[idx + n_cols] : bottom_halo[y]);
    }
    if (has_xm) {
        add_neighbor((lx > 0) ? energy[idx - n_cols] : top_halo[y]);
    }
    if (has_yp) {
        add_neighbor(energy[idx + 1]);
    }
    if (has_ym) {
        add_neighbor(energy[idx - 1]);
    }

    energy_next[idx] = e + total;
    flux_next[idx] = total_flux[idx] + fabs(total);
}

static bool checkCuda(cudaError_t err, const char* what, int rank) {
    if (err != cudaSuccess) {
        if (rank == 0) {
            fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(err));
        }
        return false;
    }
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
    int nprocs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    int n_elems_root = 512;
    int n_iters = 10;
    bool validate = false;
    bool printResults = false;
    int parse_status = 0;
    bool show_help = false;

    if (rank == 0) {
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
                show_help = true;
            } else {
                printf("Unknown option: %s\n", argv[i]);
                parse_status = 1;
                break;
            }
        }
    }

    MPI_Bcast(&n_elems_root, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&n_iters, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&validate, 1, MPI_C_BOOL, 0, MPI_COMM_WORLD);
    MPI_Bcast(&printResults, 1, MPI_C_BOOL, 0, MPI_COMM_WORLD);
    MPI_Bcast(&parse_status, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&show_help, 1, MPI_C_BOOL, 0, MPI_COMM_WORLD);

    if (show_help) {
        if (rank == 0) {
            printUsage(argv[0]);
        }
        MPI_Finalize();
        return 0;
    }
    if (parse_status != 0) {
        if (rank == 0) {
            printUsage(argv[0]);
        }
        MPI_Finalize();
        return 1;
    }

    // Assign one accelerator per local rank (round-robin if more ranks than GPUs)
    MPI_Comm local_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local_comm);
    int local_rank = 0;
    MPI_Comm_rank(local_comm, &local_rank);

    int device_count = 0;
    cudaError_t cuerr = cudaGetDeviceCount(&device_count);
    if (cuerr != cudaSuccess || device_count <= 0) {
        if (rank == 0) {
            fprintf(stderr, "CUDA error: no usable device (%s)\n", cudaGetErrorString(cuerr));
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int device = local_rank % device_count;
    cuerr = cudaSetDevice(device);
    if (cuerr != cudaSuccess) {
        if (rank == 0) {
            fprintf(stderr, "CUDA error: cudaSetDevice failed (%s)\n", cudaGetErrorString(cuerr));
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    const int N = n_elems_root;
    const int n_elems = N * N;

    // Distribute grid rows contiguously across MPI ranks
    const int base_rows = N / nprocs;
    const int extra_rows = N % nprocs;
    const int n_rows = base_rows + (rank < extra_rows ? 1 : 0);
    const int global_r0 = rank * base_rows + std::min(rank, extra_rows);
    const int global_r1 = global_r0 + n_rows;
    const size_t n_local = static_cast<size_t>(n_rows) * static_cast<size_t>(N);

    // Install material table in device constant memory
    const Material materials[3] = {
        Material{0.8, 0.0},
        Material{0.8, 0.5},
        Material{0.8, -0.5}
    };
    val_t mat_transfer[3] = {materials[0].transfer_coeff, materials[1].transfer_coeff,
                             materials[2].transfer_coeff};
    val_t mat_external[3] = {materials[0].external_flow, materials[1].external_flow,
                             materials[2].external_flow};
    if (!checkCuda(cudaMemcpyToSymbol(c_mat_transfer, mat_transfer, sizeof(mat_transfer)), "memcpyToSymbol", rank) ||
        !checkCuda(cudaMemcpyToSymbol(c_mat_external, mat_external, sizeof(mat_external)), "memcpyToSymbol", rank)) {
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    if (rank == 0) {
        printf("Unstructured Mesh Energy Transfer Benchmark\n");
        printf("============================================\n");
        printf("Grid size: %d x %d = %d elements\n", N, N, n_elems);
        printf("Iterations: %d\n", n_iters);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("\n");
        printf("Building unstructured mesh...\n");
    }

    // Allocate device state for this rank's row block
    val_t* d_energy = nullptr;
    val_t* d_flux = nullptr;
    val_t* d_energy_next = nullptr;
    val_t* d_flux_next = nullptr;
    val_t* d_top_halo = nullptr;
    val_t* d_bottom_halo = nullptr;
    uint8_t* d_mat_idx = nullptr;
    val_t* h_send_top = nullptr;
    val_t* h_send_bottom = nullptr;
    val_t* h_recv_top = nullptr;
    val_t* h_recv_bottom = nullptr;

    if (n_local > 0) {
        bool ok = true;
        ok &= checkCuda(cudaMalloc(&d_energy, n_local * sizeof(val_t)), "cudaMalloc energy", rank);
        ok &= checkCuda(cudaMalloc(&d_flux, n_local * sizeof(val_t)), "cudaMalloc flux", rank);
        ok &= checkCuda(cudaMalloc(&d_energy_next, n_local * sizeof(val_t)), "cudaMalloc energy_next", rank);
        ok &= checkCuda(cudaMalloc(&d_flux_next, n_local * sizeof(val_t)), "cudaMalloc flux_next", rank);
        ok &= checkCuda(cudaMalloc(&d_mat_idx, n_local * sizeof(uint8_t)), "cudaMalloc mat_idx", rank);
        ok &= checkCuda(cudaMalloc(&d_top_halo, static_cast<size_t>(N) * sizeof(val_t)), "cudaMalloc top_halo", rank);
        ok &= checkCuda(cudaMalloc(&d_bottom_halo, static_cast<size_t>(N) * sizeof(val_t)), "cudaMalloc bottom_halo", rank);
        ok &= checkCuda(cudaMallocHost(&h_send_top, static_cast<size_t>(N) * sizeof(val_t)), "cudaMallocHost", rank);
        ok &= checkCuda(cudaMallocHost(&h_send_bottom, static_cast<size_t>(N) * sizeof(val_t)), "cudaMallocHost", rank);
        ok &= checkCuda(cudaMallocHost(&h_recv_top, static_cast<size_t>(N) * sizeof(val_t)), "cudaMallocHost", rank);
        ok &= checkCuda(cudaMallocHost(&h_recv_bottom, static_cast<size_t>(N) * sizeof(val_t)), "cudaMallocHost", rank);
        if (!ok) {
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        if (!checkCuda(cudaMemset(d_energy, 0, n_local * sizeof(val_t)), "cudaMemset energy", rank) ||
            !checkCuda(cudaMemset(d_flux, 0, n_local * sizeof(val_t)), "cudaMemset flux", rank) ||
            !checkCuda(cudaMemset(d_energy_next, 0, n_local * sizeof(val_t)), "cudaMemset energy_next", rank) ||
            !checkCuda(cudaMemset(d_flux_next, 0, n_local * sizeof(val_t)), "cudaMemset flux_next", rank)) {
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        // Build per-element material assignment in parallel on the host
        std::vector<uint8_t> h_mat(n_local);
#pragma omp parallel for schedule(static)
        for (long long i = 0; i < static_cast<long long>(n_local); ++i) {
            const int lx = static_cast<int>(i / N);
            const int y = static_cast<int>(i % N);
            const int gx = global_r0 + lx;
            uint8_t mat = static_cast<uint8_t>(DEFAULT_MAT_ID);
            if (gx == 0 && y == 0) {
                mat = static_cast<uint8_t>(INFLOW_MAT_ID);
            }
            if (gx == 0 && y == N - 1) {
                mat = static_cast<uint8_t>(OUTFLOW_MAT_ID);
            }
            if (gx == N - 1 && y == 0) {
                mat = static_cast<uint8_t>(OUTFLOW_MAT_ID);
            }
            if (gx == N - 1 && y == N - 1) {
                mat = static_cast<uint8_t>(INFLOW_MAT_ID);
            }
            h_mat[i] = mat;
        }
        if (!checkCuda(cudaMemcpy(d_mat_idx, h_mat.data(), n_local * sizeof(uint8_t),
                                 cudaMemcpyHostToDevice), "cudaMemcpy mat_idx", rank)) {
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    if (rank == 0) {
        // Report the same logical memory footprint as the reference implementation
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

    const int top_rank = (global_r0 > 0) ? (rank - 1) : MPI_PROC_NULL;
    const int bottom_rank = (global_r1 < N) ? (rank + 1) : MPI_PROC_NULL;

    val_t* cur_energy = d_energy;
    val_t* cur_flux = d_flux;
    val_t* next_energy = d_energy_next;
    val_t* next_flux = d_flux_next;

    const dim3 block(32, 8);
    const dim3 grid((N + block.x - 1) / block.x,
                    (n_rows + block.y - 1) / block.y);

    MPI_Barrier(MPI_COMM_WORLD);
    const double t0 = MPI_Wtime();

    if (n_local > 0) {
        for (int iter = 0; iter < n_iters; ++iter) {
            // Exchange halos with neighboring MPI ranks (old energy only)
            if (top_rank != MPI_PROC_NULL || bottom_rank != MPI_PROC_NULL) {
                if (!checkCuda(cudaMemcpy(h_send_top, cur_energy,
                                          static_cast<size_t>(N) * sizeof(val_t),
                                          cudaMemcpyDeviceToHost), "halo send top pack", rank) ||
                    !checkCuda(cudaMemcpy(h_send_bottom,
                                          cur_energy + static_cast<size_t>(n_rows - 1) * N,
                                          static_cast<size_t>(N) * sizeof(val_t),
                                          cudaMemcpyDeviceToHost), "halo send bottom pack", rank)) {
                    MPI_Abort(MPI_COMM_WORLD, 1);
                }

                MPI_Sendrecv(h_send_top, N, MPI_DOUBLE, top_rank, 1,
                             h_recv_bottom, N, MPI_DOUBLE, bottom_rank, 1,
                             MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                MPI_Sendrecv(h_send_bottom, N, MPI_DOUBLE, bottom_rank, 2,
                             h_recv_top, N, MPI_DOUBLE, top_rank, 2,
                             MPI_COMM_WORLD, MPI_STATUS_IGNORE);

                if (top_rank != MPI_PROC_NULL) {
                    if (!checkCuda(cudaMemcpy(d_top_halo, h_recv_top,
                                              static_cast<size_t>(N) * sizeof(val_t),
                                              cudaMemcpyHostToDevice), "halo top unpack", rank)) {
                        MPI_Abort(MPI_COMM_WORLD, 1);
                    }
                }
                if (bottom_rank != MPI_PROC_NULL) {
                    if (!checkCuda(cudaMemcpy(d_bottom_halo, h_recv_bottom,
                                              static_cast<size_t>(N) * sizeof(val_t),
                                              cudaMemcpyHostToDevice), "halo bottom unpack", rank)) {
                        MPI_Abort(MPI_COMM_WORLD, 1);
                    }
                }
            }

            updateElementsKernel<<<grid, block>>>(
                cur_energy, cur_flux, next_energy, next_flux, d_mat_idx,
                d_top_halo, d_bottom_halo, n_rows, N, global_r0, N);

            std::swap(cur_energy, next_energy);
            std::swap(cur_flux, next_flux);
        }

        cuerr = cudaGetLastError();
        if (!checkCuda(cuerr, "kernel launch", rank) ||
            !checkCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize", rank)) {
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const double t1 = MPI_Wtime();
    const double local_elapsed = t1 - t0;
    double max_elapsed = 0.0;
    MPI_Reduce(&local_elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    // Bring final local results to host
    std::vector<val_t> local_energy(n_local);
    std::vector<val_t> local_flux(n_local);
    if (n_local > 0) {
        if (!checkCuda(cudaMemcpy(local_energy.data(), cur_energy,
                                  n_local * sizeof(val_t), cudaMemcpyDeviceToHost),
                       "copy final energy", rank) ||
            !checkCuda(cudaMemcpy(local_flux.data(), cur_flux,
                                  n_local * sizeof(val_t), cudaMemcpyDeviceToHost),
                       "copy final flux", rank)) {
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    // Compute the order-independent hash contribution in parallel with OpenMP
    unsigned long long local_hash = 0ULL;
    const uint64_t global_base = static_cast<uint64_t>(global_r0) * static_cast<uint64_t>(N);
#pragma omp parallel for reduction(^:local_hash) schedule(static)
    for (long long i = 0; i < static_cast<long long>(n_local); ++i) {
        const uint64_t g = global_base + static_cast<uint64_t>(i);
        uint64_t e_bits = 0;
        uint64_t f_bits = 0;
        memcpy(&e_bits, &local_energy[static_cast<size_t>(i)], sizeof(uint64_t));
        memcpy(&f_bits, &local_flux[static_cast<size_t>(i)], sizeof(uint64_t));
        const uint64_t h1 = (e_bits + g) * 0x9e3779b97f4a7c15ULL;
        const uint64_t h2 = (f_bits + g) * 0xbf58476d1ce4e5b9ULL;
        local_hash ^= (h1 ^ h2);
    }
    unsigned long long global_hash = 0ULL;
    MPI_Allreduce(&local_hash, &global_hash, 1, MPI_UNSIGNED_LONG_LONG,
                  MPI_BXOR, MPI_COMM_WORLD);
    const uint64_t hash = static_cast<uint64_t>(global_hash);

    if (rank == 0) {
        const double duration_ms_d = max_elapsed * 1000.0;
        const long long duration_ms = static_cast<long long>(duration_ms_d);
        printf("Computation time: %lld ms\n", duration_ms);

        // Calculate performance metrics
        const int n_measured_iters = std::max(n_iters - 1, 1);
        const double time_per_iter = static_cast<double>(duration_ms_d) / n_measured_iters;
        const double giga_elems_per_sec = (n_measured_iters * n_elems) / (duration_ms_d / 1000.0) / 1e9;

        // Approximate FLOPS: ~22 FLOPS per element per iteration (from reference)
        const double gflops = giga_elems_per_sec * 22.0;

        printf("Performance:\n");
        printf("  Time per iteration: %.4f ms\n", time_per_iter);
        printf("  Elements/sec: %.4f GigaElements/s\n", giga_elems_per_sec);
        printf("  Performance: %.4f GFLOPS\n", gflops);

        printf("  Result hash: %016lX\n", static_cast<unsigned long>(hash));
        printf("\n");
    }

    // Gather global result arrays on rank 0 for optional output/validation
    std::vector<val_t> global_energy;
    std::vector<val_t> global_flux;
    if (validate || printResults) {
        std::vector<int> recvcounts;
        std::vector<int> displs;
        if (rank == 0) {
            recvcounts.resize(nprocs);
            displs.resize(nprocs);
        }
        const int local_count = static_cast<int>(n_local);
        MPI_Gather(&local_count, 1, MPI_INT,
                   rank == 0 ? recvcounts.data() : nullptr, 1, MPI_INT,
                   0, MPI_COMM_WORLD);
        if (rank == 0) {
            int offset = 0;
            for (int r = 0; r < nprocs; ++r) {
                displs[r] = offset;
                offset += recvcounts[r];
            }
            global_energy.resize(static_cast<size_t>(n_elems));
            if (validate) {
                global_flux.resize(static_cast<size_t>(n_elems));
            }
        }

        MPI_Gatherv(n_local > 0 ? local_energy.data() : nullptr, local_count,
                    MPI_DOUBLE, rank == 0 ? global_energy.data() : nullptr,
                    rank == 0 ? recvcounts.data() : nullptr,
                    rank == 0 ? displs.data() : nullptr,
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);

        if (validate) {
            MPI_Gatherv(n_local > 0 ? local_flux.data() : nullptr, local_count,
                        MPI_DOUBLE, rank == 0 ? global_flux.data() : nullptr,
                        rank == 0 ? recvcounts.data() : nullptr,
                        rank == 0 ? displs.data() : nullptr,
                        MPI_DOUBLE, 0, MPI_COMM_WORLD);
        }
    }

    // Print results for external validation
    if (printResults && rank == 0) {
        print_results(global_energy, "ElementEnergy");
    }

    // Validation
    int exit_code = 0;
    if (validate && rank == 0) {
        val_t energy_sum = 0.0;
        val_t flux_sum = 0.0;
        val_t energy_max = std::numeric_limits<val_t>::lowest();
        val_t energy_min = std::numeric_limits<val_t>::max();

        for (int i = 0; i < n_elems; ++i) {
            const val_t e = global_energy[static_cast<size_t>(i)];
            const val_t f = global_flux[static_cast<size_t>(i)];
            energy_sum += e;
            flux_sum += f;
            energy_max = std::max(e, energy_max);
            energy_min = std::min(e, energy_min);
        }

        printf("Validation results:\n");
        printf("  Energy sum: %.12f\n", energy_sum);
        printf("  Flux sum: %.2f\n", flux_sum);
        printf("  Energy range: [%.6f, %.6f]\n", energy_min, energy_max);

        constexpr val_t energy_epsilon = 1e-8;

        bool valid = true;
        if (!std::isfinite(energy_sum)) {
            printf("  ERROR: Energy sum is not finite\n");
            valid = false;
        } else if (std::abs(energy_sum) > energy_epsilon) {
            printf("  WARNING: Energy sum diverged from 0 (expected conservation)\n");
        }

        if (!std::isfinite(flux_sum)) {
            printf("  ERROR: Flux sum is not finite\n");
            valid = false;
        }

        if (!std::isfinite(energy_max) || !std::isfinite(energy_min)) {
            printf("  ERROR: Energy extrema are not finite\n");
            valid = false;
        }

        if (valid) {
            printf("  Validation: PASSED\n");
        }
        exit_code = valid ? 0 : 1;
    }
    if (validate) {
        MPI_Bcast(&exit_code, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }

    // Cleanup
    if (n_local > 0) {
        cudaFree(d_energy);
        cudaFree(d_flux);
        cudaFree(d_energy_next);
        cudaFree(d_flux_next);
        cudaFree(d_mat_idx);
        cudaFree(d_top_halo);
        cudaFree(d_bottom_halo);
        cudaFreeHost(h_send_top);
        cudaFreeHost(h_send_bottom);
        cudaFreeHost(h_recv_top);
        cudaFreeHost(h_recv_bottom);
    }

    MPI_Comm_free(&local_comm);
    MPI_Finalize();
    return exit_code;
}
