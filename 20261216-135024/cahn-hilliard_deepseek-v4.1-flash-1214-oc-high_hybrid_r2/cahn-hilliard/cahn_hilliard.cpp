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

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                        \
                    cudaGetErrorString(err__), __FILE__, __LINE__);            \
            MPI_Abort(MPI_COMM_WORLD, 1);                                      \
        }                                                                      \
    } while (0)

// 3D index calculation
inline constexpr size_t idx3(const size_t x, const size_t y, const size_t z, const size_t nx, const size_t ny) noexcept {
    return z * (nx * ny) + y * nx + x;
}

__device__ inline size_t didx3(const size_t x, const size_t y, const size_t zs,
                               const size_t nx, const size_t ny) noexcept {
    return zs * (nx * ny) + y * nx + x;
}

// Compute chemical potential on the local z-slab. zs is the storage z index,
// including one ghost plane at each end of the local slab.
__global__ void computeChemicalPotentialKernel(
        const double* __restrict__ c, double* __restrict__ mu,
        const size_t nx, const size_t ny, const size_t nz,
        const double dx2, const double dy2, const double dz2,
        const double gamma, const double e_AA, const double e_BB, const double e_AB) {
    const size_t plane = nx * ny;
    const size_t total = nz * plane;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    const size_t lz = tid / plane;
    const size_t rem = tid - lz * plane;
    const size_t y = rem / nx;
    const size_t x = rem - y * nx;
    const size_t zs = lz + 1;

    const size_t xp = (x < nx - 1) ? x + 1 : x;
    const size_t yp = (y < ny - 1) ? y + 1 : y;
    const size_t xn = (x > 0) ? x - 1 : 0;
    const size_t yn = (y > 0) ? y - 1 : 0;

    const double cv = c[didx3(x, y, zs, nx, ny)];
    const double cxx = (c[didx3(xp, y, zs, nx, ny)] + c[didx3(xn, y, zs, nx, ny)] -
                        2.0 * cv) / dx2;
    const double cyy = (c[didx3(x, yp, zs, nx, ny)] + c[didx3(x, yn, zs, nx, ny)] -
                        2.0 * cv) / dy2;
    const double czz = (c[didx3(x, y, zs + 1, nx, ny)] + c[didx3(x, y, zs - 1, nx, ny)] -
                        2.0 * cv) / dz2;
    const double lap = cxx + cyy + czz;

    mu[didx3(x, y, zs, nx, ny)] =
        4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB)
        + 3.0 * cv + cv * cv * cv
        - gamma * lap;
}

// Cahn-Hilliard update step on the local z-slab.
__global__ void cahnHilliardUpdateKernel(
        double* __restrict__ cnew, const double* __restrict__ cold,
        const double* __restrict__ mu,
        const size_t nx, const size_t ny, const size_t nz,
        const double D, const double dt,
        const double dx2, const double dy2, const double dz2) {
    const size_t plane = nx * ny;
    const size_t total = nz * plane;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    const size_t lz = tid / plane;
    const size_t rem = tid - lz * plane;
    const size_t y = rem / nx;
    const size_t x = rem - y * nx;
    const size_t zs = lz + 1;

    const size_t xp = (x < nx - 1) ? x + 1 : x;
    const size_t yp = (y < ny - 1) ? y + 1 : y;
    const size_t xn = (x > 0) ? x - 1 : 0;
    const size_t yn = (y > 0) ? y - 1 : 0;

    const double mv = mu[didx3(x, y, zs, nx, ny)];
    const double mxx = (mu[didx3(xp, y, zs, nx, ny)] + mu[didx3(xn, y, zs, nx, ny)] -
                        2.0 * mv) / dx2;
    const double myy = (mu[didx3(x, yp, zs, nx, ny)] + mu[didx3(x, yn, zs, nx, ny)] -
                        2.0 * mv) / dy2;
    const double mzz = (mu[didx3(x, y, zs + 1, nx, ny)] + mu[didx3(x, y, zs - 1, nx, ny)] -
                        2.0 * mv) / dz2;
    const double lap = mxx + myy + mzz;

    const size_t idx = didx3(x, y, zs, nx, ny);
    cnew[idx] = cold[idx] + dt * D * lap;
}

// Exchange the two ghost z-planes of a distributed device array.
// Layout in device memory: [ghost_lo][local plane 0 .. nz-1][ghost_hi]
static void exchangeHalo(double* d_arr,
                         const int prev_rank, const int next_rank, MPI_Comm comm,
                         double* h_send_lo, double* h_send_hi,
                         double* h_recv_lo, double* h_recv_hi,
                         const size_t plane, const size_t nz_local,
                         cudaStream_t stream) {
    if (nz_local == 0) return;
    const int count = static_cast<int>(plane);
    const size_t bytes = plane * sizeof(double);

    if (prev_rank != MPI_PROC_NULL) {
        CUDA_CHECK(cudaMemcpyAsync(h_send_lo, d_arr + plane, bytes,
                                   cudaMemcpyDeviceToHost, stream));
    }
    if (next_rank != MPI_PROC_NULL) {
        CUDA_CHECK(cudaMemcpyAsync(h_send_hi, d_arr + nz_local * plane, bytes,
                                   cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    MPI_Request reqs[4];
    int nreq = 0;
    if (prev_rank != MPI_PROC_NULL) {
        // Receive previous rank's upper boundary plane into our lower ghost.
        MPI_Irecv(h_recv_lo, count, MPI_DOUBLE, prev_rank, 0, comm, &reqs[nreq++]);
    }
    if (next_rank != MPI_PROC_NULL) {
        // Receive next rank's lower boundary plane into our upper ghost.
        MPI_Irecv(h_recv_hi, count, MPI_DOUBLE, next_rank, 1, comm, &reqs[nreq++]);
    }
    if (prev_rank != MPI_PROC_NULL) {
        // Send our lower boundary plane to the previous rank (its upper ghost).
        MPI_Isend(h_send_lo, count, MPI_DOUBLE, prev_rank, 1, comm, &reqs[nreq++]);
    }
    if (next_rank != MPI_PROC_NULL) {
        // Send our upper boundary plane to the next rank (its lower ghost).
        MPI_Isend(h_send_hi, count, MPI_DOUBLE, next_rank, 0, comm, &reqs[nreq++]);
    }
    if (nreq > 0) {
        MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
    }

    if (prev_rank != MPI_PROC_NULL) {
        CUDA_CHECK(cudaMemcpyAsync(d_arr, h_recv_lo, bytes,
                                   cudaMemcpyHostToDevice, stream));
    } else {
        // Clamped boundary at the start of the global domain.
        CUDA_CHECK(cudaMemcpyAsync(d_arr, d_arr + plane, bytes,
                                   cudaMemcpyDeviceToDevice, stream));
    }
    if (next_rank != MPI_PROC_NULL) {
        CUDA_CHECK(cudaMemcpyAsync(d_arr + (nz_local + 1) * plane, h_recv_hi, bytes,
                                   cudaMemcpyHostToDevice, stream));
    } else {
        // Clamped boundary at the end of the global domain.
        CUDA_CHECK(cudaMemcpyAsync(d_arr + (nz_local + 1) * plane,
                                   d_arr + nz_local * plane, bytes,
                                   cudaMemcpyDeviceToDevice, stream));
    }
}

// Initialize concentration field
void initializeConcentration(std::vector<double>& c, const size_t nx, const size_t ny, const size_t nz) {
    const size_t vol = nx * ny * nz;

    for (size_t z = 0; z < nz; ++z) {
        for (size_t y = 0; y < ny; ++y) {
            for (size_t x = 0; x < nx; ++x) {
                const size_t idx = idx3(x, y, z, nx, ny);
                // Generate pseudo-random value in [-1, 1]
                const size_t linear_id = z * (nx * ny) + y * nx + x;
                const double pseudo = ((((linear_id + 1) * 1299709) % vol) / static_cast<double>(vol));
                c[idx] = -1.0 + 2.0 * pseudo;
            }
        }
    }
}

void initializeConcentrationSlab(std::vector<double>& c,
                                 const size_t nx, const size_t ny,
                                 const size_t z0, const size_t nz_local,
                                 const size_t vol) {
    const size_t plane = nx * ny;
    const size_t local_size = nz_local * plane;
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < local_size; ++i) {
        const size_t lz = i / plane;
        const size_t rem = i - lz * plane;
        const size_t z = z0 + lz;
        const size_t linear_id = z * plane + rem;
        const double pseudo = ((((linear_id + 1) * 1299709) % vol) / static_cast<double>(vol));
        c[i] = -1.0 + 2.0 * pseudo;
    }
}

bool validateResult(const std::vector<double>& c, [[maybe_unused]] const size_t nx, [[maybe_unused]] const size_t ny, [[maybe_unused]] const size_t nz) {
    // Check for NaN or Inf
    for (const auto& val : c) {
        if (std::isnan(val) || std::isinf(val)) {
            printf("Validation failed: found NaN or Inf value\n");
            return false;
        }
    }
    
    // Check if values are in reasonable range for concentration field
    // After Cahn-Hilliard evolution, values should typically remain bounded
    double minVal = c[0];
    double maxVal = c[0];
    for (const auto& val : c) {
        minVal = std::min(minVal, val);
        maxVal = std::max(maxVal, val);
    }
    
    printf("Concentration range: [%.6f, %.6f]\n", minVal, maxVal);
    
    // Values should generally stay within reasonable bounds
    if (maxVal > 10.0 || minVal < -10.0) {
        printf("Validation failed: values out of expected range\n");
        return false;
    }
    
    return true;
}

void printUsage(const char* progName) {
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

    int rank = 0;
    int nprocs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    size_t nx = 64;
    size_t ny = 0;
    size_t nz = 0;
    int iterations = 20;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments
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

    if (ny == 0) ny = nx;
    if (nz == 0) nz = nx;

    if (rank == 0) {
        printf("Cahn-Hilliard Phase Separation Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Time steps: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Physical parameters
    const double dx = 1.0;
    const double dy = 1.0;
    const double dz = 1.0;
    const double dt = 0.01;
    const double e_AA = -(2.0 / 9.0);
    const double e_BB = -(2.0 / 9.0);
    const double e_AB = (2.0 / 9.0);
    const double gamma = 0.5;
    const double D = 1.0;
    const double dx2 = dx * dx;
    const double dy2 = dy * dy;
    const double dz2 = dz * dz;

    const size_t plane = nx * ny;
    const size_t vol = nx * ny * nz;

    // Domain decomposition along z.  Groups of ranks are one slab each.
    const size_t base = nz / static_cast<size_t>(nprocs);
    const size_t rem = nz % static_cast<size_t>(nprocs);
    const size_t z0 = static_cast<size_t>(rank) * base +
                       std::min(static_cast<size_t>(rank), rem);
    const size_t nz_local = base + (static_cast<size_t>(rank) < rem ? 1 : 0);
    const size_t local_size = nz_local * plane;

    // Active communicator for ranks that own at least one z-plane.
    MPI_Comm active_comm = MPI_COMM_NULL;
    MPI_Comm_split(MPI_COMM_WORLD, nz_local > 0 ? 0 : 1, rank, &active_comm);
    int active_rank = -1;
    int active_size = 0;
    if (nz_local > 0) {
        MPI_Comm_rank(active_comm, &active_rank);
        MPI_Comm_size(active_comm, &active_size);
    }
    const int prev_rank = (nz_local > 0 && active_rank > 0) ? active_rank - 1 : MPI_PROC_NULL;
    const int next_rank = (nz_local > 0 && active_rank + 1 < active_size) ? active_rank + 1 : MPI_PROC_NULL;

    // Select a GPU for this rank (round-robin over locally visible devices).
    MPI_Comm shared_comm = MPI_COMM_NULL;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shared_comm);
    int local_rank = 0;
    if (shared_comm != MPI_COMM_NULL) {
        MPI_Comm_rank(shared_comm, &local_rank);
    }
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count > 0) {
        CUDA_CHECK(cudaSetDevice(local_rank % device_count));
    }

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    double* d_cold = nullptr;
    double* d_cnew = nullptr;
    double* d_mu = nullptr;
    double* h_send_lo = nullptr;
    double* h_send_hi = nullptr;
    double* h_recv_lo = nullptr;
    double* h_recv_hi = nullptr;

    if (nz_local > 0) {
        const size_t dev_elems = (nz_local + 2) * plane;
        CUDA_CHECK(cudaMalloc(&d_cold, dev_elems * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_cnew, dev_elems * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_mu, dev_elems * sizeof(double)));
        const size_t halo_bytes = plane * sizeof(double);
        CUDA_CHECK(cudaMallocHost(&h_send_lo, halo_bytes));
        CUDA_CHECK(cudaMallocHost(&h_send_hi, halo_bytes));
        CUDA_CHECK(cudaMallocHost(&h_recv_lo, halo_bytes));
        CUDA_CHECK(cudaMallocHost(&h_recv_hi, halo_bytes));
    }

    // Initialize concentration field on the host with OpenMP, then upload.
    std::vector<double> host_local(local_size);
    if (rank == 0) {
        printf("Initializing concentration field...\n");
    }
    if (nz_local > 0) {
        initializeConcentrationSlab(host_local, nx, ny, z0, nz_local, vol);
        CUDA_CHECK(cudaMemcpyAsync(d_cold + plane, host_local.data(),
                                   local_size * sizeof(double),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    if (rank == 0) {
        printf("Running Cahn-Hilliard simulation...\n");
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    for (int t = 0; t < iterations; ++t) {
        if (nz_local > 0) {
            exchangeHalo(d_cold, prev_rank, next_rank, active_comm,
                         h_send_lo, h_send_hi, h_recv_lo, h_recv_hi,
                         plane, nz_local, stream);

            const size_t total = local_size;
            const unsigned int block = 256;
            const unsigned int grid = static_cast<unsigned int>((total + block - 1) / block);
            computeChemicalPotentialKernel<<<grid, block, 0, stream>>>(
                d_cold, d_mu, nx, ny, nz_local, dx2, dy2, dz2,
                gamma, e_AA, e_BB, e_AB);
            CUDA_CHECK(cudaGetLastError());

            exchangeHalo(d_mu, prev_rank, next_rank, active_comm,
                         h_send_lo, h_send_hi, h_recv_lo, h_recv_hi,
                         plane, nz_local, stream);

            cahnHilliardUpdateKernel<<<grid, block, 0, stream>>>(
                d_cnew, d_cold, d_mu, nx, ny, nz_local,
                D, dt, dx2, dy2, dz2);
            CUDA_CHECK(cudaGetLastError());

            std::swap(d_cold, d_cnew);
        }
    }
    if (nz_local > 0) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    long local_ms = duration.count();
    long max_ms = 0;
    MPI_Reduce(&local_ms, &max_ms, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Computation time: %ld ms\n", max_ms);

        // Calculate performance
        double cellUpdates = (double)vol * iterations;
        double mcups = cellUpdates / (max_ms / 1000.0) / 1e6;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
    }

    int return_code = 0;
    if (printResults || validate) {
        if (nz_local > 0) {
            CUDA_CHECK(cudaMemcpyAsync(host_local.data(), d_cold + plane,
                                       local_size * sizeof(double),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        std::vector<int> recvcounts;
        std::vector<int> displs;
        std::vector<double> global;
        if (rank == 0) {
            recvcounts.resize(nprocs);
            displs.resize(nprocs);
            for (int r = 0; r < nprocs; ++r) {
                const size_t rc = base + (static_cast<size_t>(r) < rem ? 1 : 0);
                const size_t rz0 = static_cast<size_t>(r) * base +
                                   std::min(static_cast<size_t>(r), rem);
                recvcounts[r] = static_cast<int>(rc * plane);
                displs[r] = static_cast<int>(rz0 * plane);
            }
            global.resize(vol);
        }
        MPI_Gatherv(host_local.data(), static_cast<int>(local_size), MPI_DOUBLE,
                    rank == 0 ? global.data() : nullptr,
                    rank == 0 ? recvcounts.data() : nullptr,
                    rank == 0 ? displs.data() : nullptr,
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            // Print results for external validation
            if (printResults) {
                print_results(global, "Concentration");
            }

            // Validation
            if (validate) {
                printf("Validating result...\n");
                bool valid = validateResult(global, nx, ny, nz);
                if (valid) {
                    printf("Validation: PASSED\n");
                } else {
                    printf("Validation: FAILED\n");
                    return_code = 1;
                }
            }
        }
    }

    if (nz_local > 0) {
        CUDA_CHECK(cudaFreeHost(h_send_lo));
        CUDA_CHECK(cudaFreeHost(h_send_hi));
        CUDA_CHECK(cudaFreeHost(h_recv_lo));
        CUDA_CHECK(cudaFreeHost(h_recv_hi));
        CUDA_CHECK(cudaFree(d_cold));
        CUDA_CHECK(cudaFree(d_cnew));
        CUDA_CHECK(cudaFree(d_mu));
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    if (shared_comm != MPI_COMM_NULL) MPI_Comm_free(&shared_comm);
    if (active_comm != MPI_COMM_NULL) MPI_Comm_free(&active_comm);
    MPI_Finalize();
    return return_code;
}
