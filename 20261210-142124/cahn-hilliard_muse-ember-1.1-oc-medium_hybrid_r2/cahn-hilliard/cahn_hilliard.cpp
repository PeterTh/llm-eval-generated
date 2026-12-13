// Hybrid MPI + OpenMP + CUDA Cahn-Hilliard benchmark.
//
// Parallelization strategy (used unconditionally):
//   * MPI: 1D slab decomposition along z. Rank r owns a contiguous range
//     of z-planes; each step exchanges one ghost plane of `c` (before the
//     chemical-potential stencil) and one ghost plane of `mu` (before the
//     concentration update) with the neighbouring slabs. Global boundary
//     planes use the original clamped (replicate-edge) condition, filled
//     by a device-side replicate copy instead of communication.
//   * CUDA: one GPU per MPI rank (rank % device_count). Both 7-point
//     stencils run as GPU kernels on data resident on the device for the
//     whole run (no per-step host transfers except halo staging).
//     Each kernel is split into an "interior" part (z-planes that do not
//     need the incoming halo) and a "boundary" part (the two owned planes
//     adjacent to a halo). The interior part is launched on the compute
//     stream while the halo exchange is in flight on the host, so
//     communication overlaps computation; the boundary part waits on an
//     event recorded after the halo upload.
//   * OpenMP: host-side work that is naturally thread-parallel --
//     initialization of the concentration field, final field validation
//     (min/max/NaN reduction), and (via the runtime) threading of the
//     host code around the MPI calls. Halo planes are contiguous slices
//     of the z-major layout, so staging needs no packing loop.
//
// Semantics are identical to the serial code: same initialization
// formula (global linear id), same stencil arithmetic and clamped
// boundaries, same swap of old/new concentration buffers.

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

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t _err = (expr);                                             \
        if (_err != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__,        \
                         __LINE__, cudaGetErrorString(_err));                  \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// Device kernels
// Local layout is z-major with one ghost plane on each side:
//   local z = 0            : low ghost plane
//   local z = 1 .. LZ-2    : owned planes (global z = z0 + lz - 1)
//   local z = LZ-1         : high ghost plane
// x/y boundaries are the global boundaries (full nx, ny per rank) and are
// handled by index clamping exactly as in the serial code.
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256)
    computeChemicalPotentialKernel(const double *__restrict__ c,
                                   double *__restrict__ mu, const int nx,
                                   const int ny, const int z_begin,
                                   const double inv_dx2, const double inv_dy2,
                                   const double inv_dz2, const double gamma,
                                   const double e_AA, const double e_BB,
                                   const double e_AB) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= nx || y >= ny) return;
    const int z = z_begin + blockIdx.z;

    const int xp = (x < nx - 1) ? x + 1 : x;
    const int xn = (x > 0) ? x - 1 : 0;
    const int yp = (y < ny - 1) ? y + 1 : y;
    const int yn = (y > 0) ? y - 1 : 0;

    const int plane = nx * ny;
    const int base = z * plane + y * nx;
    const double cv = c[base + x];

    const double cxx = (c[base + xp] + c[base + xn] - 2.0 * cv) * inv_dx2;
    const double cyy =
        (c[z * plane + yp * nx + x] + c[z * plane + yn * nx + x] - 2.0 * cv) *
        inv_dy2;
    const double czz =
        (c[base + x + plane] + c[base + x - plane] - 2.0 * cv) * inv_dz2;

    const double lap = cxx + cyy + czz;
    mu[base + x] = 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB) +
                   3.0 * cv + cv * cv * cv - gamma * lap;
}

__global__ void __launch_bounds__(256)
    cahnHilliardUpdateKernel(const double *__restrict__ cold,
                             const double *__restrict__ mu,
                             double *__restrict__ cnew, const int nx,
                             const int ny, const int z_begin,
                             const double inv_dx2, const double inv_dy2,
                             const double inv_dz2, const double coeff) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= nx || y >= ny) return;
    const int z = z_begin + blockIdx.z;

    const int xp = (x < nx - 1) ? x + 1 : x;
    const int xn = (x > 0) ? x - 1 : 0;
    const int yp = (y < ny - 1) ? y + 1 : y;
    const int yn = (y > 0) ? y - 1 : 0;

    const int plane = nx * ny;
    const int base = z * plane + y * nx;
    const double mv = mu[base + x];

    const double mxx = (mu[base + xp] + mu[base + xn] - 2.0 * mv) * inv_dx2;
    const double myy =
        (mu[z * plane + yp * nx + x] + mu[z * plane + yn * nx + x] - 2.0 * mv) *
        inv_dy2;
    const double mzz =
        (mu[base + x + plane] + mu[base + x - plane] - 2.0 * mv) * inv_dz2;

    cnew[base + x] = cold[base + x] + coeff * (mxx + myy + mzz);
}

// Validation with OpenMP reduction (same checks as the serial code).
bool validateResult(const std::vector<double> &c) {
    if (c.empty()) return true;
    double minVal = c[0];
    double maxVal = c[0];
    int bad = 0;
    const size_t n = c.size();
#pragma omp parallel for reduction(min : minVal) reduction(max : maxVal) \
    reduction(| : bad) schedule(static)
    for (size_t i = 0; i < n; ++i) {
        const double v = c[i];
        if (std::isnan(v) || std::isinf(v)) bad = 1;
        minVal = std::min(minVal, v);
        maxVal = std::max(maxVal, v);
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

void printUsage(const char *progName) {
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

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, world = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world);
    const bool isRoot = (rank == 0);

    size_t nx = 64, ny = 0, nz = 0;
    int iterations = 20;
    bool validate = false;
    bool printResults = false;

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
            if (isRoot) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (isRoot) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }
    if (ny == 0) ny = nx;
    if (nz == 0) nz = nx;
    if (nx == 0 || ny == 0 || nz == 0 || iterations < 0) {
        if (isRoot) printf("Invalid grid size or iteration count\n");
        MPI_Finalize();
        return 1;
    }

    // ---- GPU selection: one device per rank, round-robin if oversubscribed.
    int numDevices = 0;
    CUDA_CHECK(cudaGetDeviceCount(&numDevices));
    if (numDevices <= 0) {
        if (isRoot) fprintf(stderr, "No CUDA device available\n");
        MPI_Finalize();
        return 1;
    }
    CUDA_CHECK(cudaSetDevice(rank % numDevices));

    // ---- 1D slab decomposition along z.
    const int active = (int)std::min<size_t>((size_t)world, nz);
    const bool isActive = rank < active;
    const size_t baseSlab = nz / (size_t)active;
    const size_t remSlab = nz % (size_t)active;
    const size_t nzLocal =
        isActive ? baseSlab + ((size_t)rank < remSlab ? 1 : 0) : 0;
    const size_t z0 = isActive
                          ? (size_t)rank * baseSlab +
                                std::min<size_t>((size_t)rank, remSlab)
                          : 0;
    const bool hasPrev = isActive && rank > 0;
    const bool hasNext = isActive && (rank + 1 < active);

    const int LZ = (int)nzLocal + 2;                 // local z incl. ghosts
    const size_t planeElems = nx * ny;
    const size_t planeBytes = planeElems * sizeof(double);
    const size_t localElems = planeElems * (size_t)std::max(LZ, 2);

    // Physical parameters (unchanged).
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

    if (isRoot) {
        printf("Cahn-Hilliard Phase Separation Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Time steps: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("MPI ranks: %d, OpenMP threads/rank: %d, GPUs: %d\n", world,
               omp_get_max_threads(), numDevices);
        printf("Initializing concentration field...\n");
        fflush(stdout);
    }

    // ---- Allocate device fields and pinned halo staging buffers.
    double *dCold = nullptr, *dCnew = nullptr, *dMu = nullptr;
    CUDA_CHECK(cudaMalloc(&dCold, localElems * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dCnew, localElems * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dMu, localElems * sizeof(double)));

    double *pinSendLo = nullptr, *pinSendHi = nullptr, *pinRecvLo = nullptr,
           *pinRecvHi = nullptr;
    const size_t pinBytes = std::max<size_t>(planeBytes, sizeof(double));
    CUDA_CHECK(cudaHostAlloc(&pinSendLo, pinBytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&pinSendHi, pinBytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&pinRecvLo, pinBytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&pinRecvHi, pinBytes, cudaHostAllocDefault));

    cudaStream_t compStream, commStream;
    cudaEvent_t haloReady, computeDone;
    CUDA_CHECK(cudaStreamCreateWithFlags(&compStream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&commStream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&haloReady, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&computeDone, cudaEventDisableTiming));

    // ---- Initialize owned planes on the host (OpenMP), same formula as
    // the serial code but keyed on the global linear id.
    {
        std::vector<double> host(localElems, 0.0);
        const size_t vol = nx * ny * nz;
        if (nzLocal > 0) {
#pragma omp parallel for collapse(2) schedule(static)
            for (size_t lz = 0; lz < nzLocal; ++lz) {
                for (size_t y = 0; y < ny; ++y) {
                    const size_t gz = z0 + lz;
                    double *row = &host[(lz + 1) * planeElems + y * nx];
                    for (size_t x = 0; x < nx; ++x) {
                        const size_t linear_id = gz * planeElems + y * nx + x;
                        const double pseudo =
                            ((((linear_id + 1) * 1299709) % vol) /
                             static_cast<double>(vol));
                        row[x] = -1.0 + 2.0 * pseudo;
                    }
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(dCold, host.data(),
                              localElems * sizeof(double),
                              cudaMemcpyHostToDevice));
    }

    const dim3 block(32, 8);
    auto launchMu = [&](const double *c, double *mu, int zlo, int zhi) {
        if (zhi <= zlo || nzLocal == 0) return;
        dim3 grid((unsigned)((nx + block.x - 1) / block.x),
                  (unsigned)((ny + block.y - 1) / block.y),
                  (unsigned)(zhi - zlo));
        computeChemicalPotentialKernel<<<grid, block, 0, compStream>>>(
            c, mu, (int)nx, (int)ny, zlo, inv_dx2, inv_dy2, inv_dz2, gamma,
            e_AA, e_BB, e_AB);
    };
    auto launchUpdate = [&](const double *cold, const double *mu,
                            double *cnew, int zlo, int zhi) {
        if (zhi <= zlo || nzLocal == 0) return;
        dim3 grid((unsigned)((nx + block.x - 1) / block.x),
                  (unsigned)((ny + block.y - 1) / block.y),
                  (unsigned)(zhi - zlo));
        cahnHilliardUpdateKernel<<<grid, block, 0, compStream>>>(
            cold, mu, cnew, (int)nx, (int)ny, zlo, inv_dx2, inv_dy2, inv_dz2,
            coeff);
    };

    // Interior planes need no incoming halo; boundary planes are the first
    // and last owned planes (local z = 1 and LZ-2).
    const int intLo = 2, intHi = LZ - 2;  // interior: [intLo, intHi)
    const int bndHi = LZ - 2;             // last owned local z

    // Halo exchange phase 1: stage owned boundary planes to pinned host
    // memory and post non-blocking MPI transfers. The caller then launches
    // the interior kernel (GPU work overlaps MPI), then phase 2.
    MPI_Request reqs[4];
    int nreqs = 0;
    auto haloStageStart = [&](const double *field, int tag) {
        nreqs = 0;
        if (nzLocal == 0) return;
        CUDA_CHECK(cudaMemcpyAsync(pinSendLo, field + planeElems, planeBytes,
                                   cudaMemcpyDeviceToHost, commStream));
        CUDA_CHECK(cudaMemcpyAsync(pinSendHi, field + (size_t)bndHi * planeElems,
                                   planeBytes, cudaMemcpyDeviceToHost,
                                   commStream));
        CUDA_CHECK(cudaStreamSynchronize(commStream));
        const int cnt = (int)planeElems;
        if (hasPrev)
            MPI_Isend(pinSendLo, cnt, MPI_DOUBLE, rank - 1, tag,
                      MPI_COMM_WORLD, &reqs[nreqs++]);
        if (hasNext)
            MPI_Isend(pinSendHi, cnt, MPI_DOUBLE, rank + 1, tag,
                      MPI_COMM_WORLD, &reqs[nreqs++]);
        if (hasPrev)
            MPI_Irecv(pinRecvLo, cnt, MPI_DOUBLE, rank - 1, tag,
                      MPI_COMM_WORLD, &reqs[nreqs++]);
        if (hasNext)
            MPI_Irecv(pinRecvHi, cnt, MPI_DOUBLE, rank + 1, tag,
                      MPI_COMM_WORLD, &reqs[nreqs++]);
    };
    auto haloStageFinish = [&](double *field) {
        if (nreqs > 0) MPI_Waitall(nreqs, reqs, MPI_STATUSES_IGNORE);
        if (nzLocal == 0) return;
        if (hasPrev) {
            CUDA_CHECK(cudaMemcpyAsync(field, pinRecvLo, planeBytes,
                                       cudaMemcpyHostToDevice, commStream));
        } else {  // global low boundary: replicate first owned plane
            CUDA_CHECK(cudaMemcpyAsync(field, field + planeElems, planeBytes,
                                       cudaMemcpyDeviceToDevice, commStream));
        }
        if (hasNext) {
            CUDA_CHECK(cudaMemcpyAsync(field + (size_t)(LZ - 1) * planeElems,
                                       pinRecvHi, planeBytes,
                                       cudaMemcpyHostToDevice, commStream));
        } else {  // global high boundary: replicate last owned plane
            CUDA_CHECK(cudaMemcpyAsync(
                field + (size_t)(LZ - 1) * planeElems,
                field + (size_t)bndHi * planeElems, planeBytes,
                cudaMemcpyDeviceToDevice, commStream));
        }
        CUDA_CHECK(cudaEventRecord(haloReady, commStream));
        CUDA_CHECK(cudaStreamWaitEvent(compStream, haloReady, 0));
    };

    if (isRoot) {
        printf("Running Cahn-Hilliard simulation...\n");
        fflush(stdout);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    double *curCold = dCold;
    double *curNew = dCnew;
    for (int t = 0; t < iterations; ++t) {
        // --- chemical potential from curCold. The comm stream must wait
        // for the previous step's update kernels producing curCold.
        CUDA_CHECK(cudaEventRecord(computeDone, compStream));
        CUDA_CHECK(cudaStreamWaitEvent(commStream, computeDone, 0));
        haloStageStart(curCold, 100);
        launchMu(curCold, dMu, intLo, intHi);            // interior, overlaps MPI
        haloStageFinish(curCold);
        launchMu(curCold, dMu, 1, 2);                    // low owned plane
        if (bndHi > 1) launchMu(curCold, dMu, bndHi, bndHi + 1);
        CUDA_CHECK(cudaEventRecord(computeDone, compStream));

        // --- concentration update from mu; stage mu boundary planes out,
        // waiting (on the comm stream) only for the mu kernels above.
        CUDA_CHECK(cudaStreamWaitEvent(commStream, computeDone, 0));
        haloStageStart(dMu, 200);
        launchUpdate(curCold, dMu, curNew, intLo, intHi);  // interior
        haloStageFinish(dMu);
        launchUpdate(curCold, dMu, curNew, 1, 2);
        if (bndHi > 1) launchUpdate(curCold, dMu, curNew, bndHi, bndHi + 1);

        std::swap(curCold, curNew);
    }

    CUDA_CHECK(cudaStreamSynchronize(compStream));
    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    long elapsedMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(end - start)
            .count();
    long maxElapsedMs = 0;
    MPI_Reduce(&elapsedMs, &maxElapsedMs, 1, MPI_LONG, MPI_MAX, 0,
               MPI_COMM_WORLD);

    if (isRoot) {
        double elapsedSec = maxElapsedMs / 1000.0;
        printf("Computation time: %ld ms\n", maxElapsedMs);
        double cellUpdates =
            (double)(nx * ny * nz) * (double)iterations;
        double mcups = elapsedSec > 0.0 ? cellUpdates / elapsedSec / 1e6 : 0.0;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
        fflush(stdout);
    }

    int exitCode = 0;
    if (printResults || validate) {
        // Gather the global field (owned planes, in z order) on rank 0.
        std::vector<double> chunk(planeElems * nzLocal);
        if (nzLocal > 0) {
            CUDA_CHECK(cudaMemcpy(chunk.data(), curCold + planeElems,
                                  chunk.size() * sizeof(double),
                                  cudaMemcpyDeviceToHost));
        }
        std::vector<int> counts(world), displs(world);
        for (int r = 0; r < world; ++r) {
            size_t nzl = 0;
            if (r < active) {
                nzl = baseSlab + ((size_t)r < remSlab ? 1 : 0);
            }
            counts[r] = (int)(nzl * planeElems);
            displs[r] = (r == 0) ? 0 : displs[r - 1] + counts[r - 1];
        }
        std::vector<double> global;
        if (isRoot) global.resize(nx * ny * nz);
        MPI_Gatherv(chunk.data(), (int)chunk.size(), MPI_DOUBLE,
                    isRoot ? global.data() : nullptr,
                    counts.data(), displs.data(), MPI_DOUBLE, 0,
                    MPI_COMM_WORLD);

        if (isRoot) {
            if (printResults) print_results(global, "Concentration");
            if (validate) {
                printf("Validating result...\n");
                bool valid = validateResult(global);
                printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
                exitCode = valid ? 0 : 1;
            }
        }
        MPI_Bcast(&exitCode, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }

    CUDA_CHECK(cudaFree(dCold));
    CUDA_CHECK(cudaFree(dCnew));
    CUDA_CHECK(cudaFree(dMu));
    CUDA_CHECK(cudaFreeHost(pinSendLo));
    CUDA_CHECK(cudaFreeHost(pinSendHi));
    CUDA_CHECK(cudaFreeHost(pinRecvLo));
    CUDA_CHECK(cudaFreeHost(pinRecvHi));
    CUDA_CHECK(cudaStreamDestroy(compStream));
    CUDA_CHECK(cudaStreamDestroy(commStream));
    CUDA_CHECK(cudaEventDestroy(haloReady));
    CUDA_CHECK(cudaEventDestroy(computeDone));
    MPI_Finalize();
    return exitCode;
}
