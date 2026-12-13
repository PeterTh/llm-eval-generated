#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>

#include "../common/results_output.hpp"

using Real = double;

#define CUDA_CHECK(call)                                                            \
    do {                                                                            \
        cudaError_t err_ = (call);                                                  \
        if (err_ != cudaSuccess) {                                                  \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__,    \
                         __LINE__, cudaGetErrorString(err_));                        \
            MPI_Abort(MPI_COMM_WORLD, 1);                                           \
        }                                                                           \
    } while (0)

// ---------------------------------------------------------------------------
// CUDA stencil kernel.
//
// Buffer layout (padded by one ghost cell on every side):
//   idx(x,y,z) = (z * padY + y) * padX + x,   padX = lx+2, padY = ly+2.
// Thread (ix,iy) in [0,lx)x[0,ly), blockIdx.z = local iz in [0,lz).
// Global-boundary cells are copied unchanged, interior cells are the
// 7-point average -- exactly the arithmetic/order of the serial code.
// ---------------------------------------------------------------------------
__global__ void stencilKernel(const Real* __restrict__ in,
                              Real* __restrict__ out,
                              int lx, int ly, int lz,
                              int padX, int padY,
                              int gx0, int gy0, int gz0,
                              int nx, int ny, int nz,
                              int mode, // 0=interior rectangle, 1=border, 2=all
                              int rx0, int rx1, int ry0, int ry1, int rz0, int rz1)
{
    const int ix = blockIdx.x * blockDim.x + threadIdx.x; // local, 0-based
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    const int iz = blockIdx.z;
    if (ix >= lx || iy >= ly || iz >= lz) return;
    if (mode != 2) {
        const bool inRect = (ix >= rx0 && ix < rx1 && iy >= ry0 && iy < ry1 && iz >= rz0 && iz < rz1);
        if ((mode == 0) != inRect) return;
    }

    const int px = ix + 1; // padded coordinates
    const int py = iy + 1;
    const int pz = iz + 1;
    const size_t idx = (size_t)pz * padY * padX + (size_t)py * padX + px;

    const int gx = gx0 + ix;
    const int gy = gy0 + iy;
    const int gz = gz0 + iz;

    if (gx == 0 || gx == nx - 1 || gy == 0 || gy == ny - 1 ||
        gz == 0 || gz == nz - 1) {
        out[idx] = in[idx];
        return;
    }

    const size_t strideY = (size_t)padX;
    const size_t strideZ = (size_t)padX * padY;

    const Real center = in[idx];
    const Real left   = in[idx - 1];
    const Real right  = in[idx + 1];
    const Real front  = in[idx - strideY];
    const Real back   = in[idx + strideY];
    const Real bottom = in[idx - strideZ];
    const Real top    = in[idx + strideZ];

    // Same summation order and division as the original code.
    out[idx] = (center + left + right + front + back + bottom + top) / 7.0;
}

// Face pack (ToGhost=false): padded volume -> contiguous face buffer.
// Face unpack (ToGhost=true): contiguous face buffer -> ghost plane.
template <bool ToGhost>
__global__ void faceKernel(const Real* __restrict__ src, Real* __restrict__ dst,
                           int dim, int side,
                           int lx, int ly, int lz, int padX, int padY, size_t n)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int xpad, ypad, zpad;
    const int lo = ToGhost ? 0 : 1; // padded coord of the low face/ghost plane
    if (dim == 0) {
        const int y = (int)(i % (size_t)ly);
        const int z = (int)(i / (size_t)ly);
        xpad = side ? (ToGhost ? lx + 1 : lx) : lo;
        ypad = y + 1; zpad = z + 1;
    } else if (dim == 1) {
        const int x = (int)(i % (size_t)lx);
        const int z = (int)(i / (size_t)lx);
        ypad = side ? (ToGhost ? ly + 1 : ly) : lo;
        xpad = x + 1; zpad = z + 1;
    } else {
        const int x = (int)(i % (size_t)lx);
        const int y = (int)(i / (size_t)lx);
        zpad = side ? (ToGhost ? lz + 1 : lz) : lo;
        xpad = x + 1; ypad = y + 1;
    }
    const size_t padIdx = ((size_t)zpad * padY + ypad) * padX + xpad;
    if (ToGhost) dst[padIdx] = src[i];
    else         dst[i] = src[padIdx];
}

inline constexpr size_t idx3(const size_t x, const size_t y, const size_t z, const size_t nx, const size_t ny) noexcept {
    return z * (nx * ny) + y * nx + x;
}

bool validateResult(const std::vector<Real>& grid, [[maybe_unused]] const size_t nx, [[maybe_unused]] const size_t ny, [[maybe_unused]] const size_t nz) {
    // Simple sanity checks (unchanged from the original code)
    for (const auto& val : grid) {
        if (std::isnan(val) || std::isinf(val)) {
            printf("Validation failed: found NaN or Inf value\n");
            return false;
        }
    }
    Real minVal = grid[0];
    Real maxVal = grid[0];
    for (const auto& val : grid) {
        minVal = std::min(minVal, val);
        maxVal = std::max(maxVal, val);
    }
    printf("Value range: [%.6f, %.6f]\n", minVal, maxVal);
    if (maxVal > 1e6 || minVal < -1e6) {
        printf("Validation failed: values out of expected range\n");
        return false;
    }
    return true;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -x <num>     Grid size in X dimension (default: 128)\n");
    printf("  -y <num>     Grid size in Y dimension (default: same as X)\n");
    printf("  -z <num>     Grid size in Z dimension (default: same as X)\n");
    printf("  -i <num>     Number of iterations (default: 10)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

// Partition [0,G) into `parts` contiguous blocks; block `coord`.
static void partition(size_t G, int parts, int coord, size_t& start, size_t& len) {
    const size_t base = G / (size_t)parts;
    const size_t rem  = G % (size_t)parts;
    len   = base + ((size_t)coord < rem ? 1 : 0);
    start = (size_t)coord * base + std::min((size_t)coord, rem);
}

int main(int argc, char** argv) {
    // --- MPI init (funneled: MPI is only called from the master thread;
    //     OpenMP threads do pure host computation) -------------------------
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank = 0, nproc = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nproc);
    const bool isRoot = (rank == 0);

    size_t nx = 128, ny = 0, nz = 0;
    int iterations = 10;
    bool validate = false;
    bool printResults = false;
    int parseError = 0;
    bool help = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-x") == 0 && i + 1 < argc) nx = (size_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "-y") == 0 && i + 1 < argc) ny = (size_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "-z") == 0 && i + 1 < argc) nz = (size_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) iterations = atoi(argv[++i]);
        else if (strcmp(argv[i], "-v") == 0) validate = true;
        else if (strcmp(argv[i], "-r") == 0) printResults = true;
        else if (strcmp(argv[i], "-h") == 0) help = true;
        else { parseError = 1; break; }
    }
    if (help || parseError) {
        if (isRoot) {
            if (parseError) printf("Unknown option\n");
            printUsage(argv[0]);
        }
        MPI_Finalize();
        return help ? 0 : 1;
    }

    if (ny == 0) ny = nx;
    if (nz == 0) nz = nx;

    // --- CUDA device: one GPU per MPI rank (round-robin if oversubscribed) -
    int numGPUs = 1;
    CUDA_CHECK(cudaGetDeviceCount(&numGPUs));
    if (numGPUs < 1) {
        if (isRoot) std::fprintf(stderr, "No CUDA device available\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const int device = rank % numGPUs;
    CUDA_CHECK(cudaSetDevice(device));
    cudaStream_t stream;        // communication stream (pack/copy/unpack)
    cudaStream_t computeStream; // stencil kernels (overlaps communication)
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&computeStream, cudaStreamNonBlocking));
    cudaEvent_t evComm, evDone;
    CUDA_CHECK(cudaEventCreateWithFlags(&evComm, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&evDone, cudaEventDisableTiming));

    // --- 3D Cartesian decomposition over MPI ranks -------------------------
    std::array<int, 3> dims = {0, 0, 0}; // 0 = let MPI_Dims_create choose
    MPI_Dims_create(nproc, 3, dims.data());
    std::array<int, 3> periods = {0, 0, 0};
    MPI_Comm cart = MPI_COMM_WORLD;
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims.data(), periods.data(), 0, &cart);
    int cartRank = rank;
    MPI_Comm_rank(cart, &cartRank);
    std::array<int, 3> coords = {0, 0, 0};
    MPI_Cart_coords(cart, cartRank, 3, coords.data());
    CUDA_CHECK(cudaSetDevice(cartRank % numGPUs));

    const size_t G[3] = {nx, ny, nz};
    size_t start[3], len[3];
    for (int d = 0; d < 3; ++d) partition(G[d], dims[d], coords[d], start[d], len[d]);
    const size_t lx = len[0], ly = len[1], lz = len[2];
    const size_t padX = lx + 2, padY = ly + 2, padZ = lz + 2;
    const size_t padNum = padX * padY * padZ;
    const size_t localNum = lx * ly * lz;

    if (isRoot) {
        printf("3D Stencil Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Iterations: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("MPI ranks: %d (%dx%dx%d), GPUs: %d, OpenMP threads: %d\n",
               nproc, dims[0], dims[1], dims[2], numGPUs, omp_get_max_threads());
    }

    // Neighbours in each direction (-1 = none / global boundary side).
    int nbrLo[3] = {-2, -2, -2}, nbrHi[3] = {-2, -2, -2};
    for (int d = 0; d < 3; ++d) MPI_Cart_shift(cart, d, 1, &nbrLo[d], &nbrHi[d]);

    // Face element counts: x-face = ly*lz, y-face = lx*lz, z-face = lx*ly.
    const size_t faceNum[3] = {ly * lz, lx * lz, lx * ly};

    // --- Allocate device double buffers and host staging -------------------
    Real *dBuf[2] = {nullptr, nullptr};
    CUDA_CHECK(cudaMalloc(&dBuf[0], padNum * sizeof(Real)));
    CUDA_CHECK(cudaMalloc(&dBuf[1], padNum * sizeof(Real)));

    // Pinned send/recv face buffers (page-locked: async copies, fast MPI),
    // plus contiguous device face buffers used by the pack/unpack kernels.
    Real* hSend[3][2] = {}; // [dir][0=lo,1=hi]
    Real* hRecv[3][2] = {};
    Real* dSend[3][2] = {};
    Real* dRecv[3][2] = {};
    for (int d = 0; d < 3; ++d) {
        if (faceNum[d] == 0) continue;
        for (int s = 0; s < 2; ++s) {
            const int nbr = (s == 0 ? nbrLo[d] : nbrHi[d]);
            if (nbr == MPI_PROC_NULL) continue;
            CUDA_CHECK(cudaMallocHost(&hSend[d][s], faceNum[d] * sizeof(Real)));
            CUDA_CHECK(cudaMallocHost(&hRecv[d][s], faceNum[d] * sizeof(Real)));
            CUDA_CHECK(cudaMalloc(&dSend[d][s], faceNum[d] * sizeof(Real)));
            CUDA_CHECK(cudaMalloc(&dRecv[d][s], faceNum[d] * sizeof(Real)));
        }
    }

    // --- Initialize local block on host with OpenMP, upload to device ------
    if (isRoot) printf("Initializing grid...\n");
    {
        std::vector<Real> hostPad(padNum, 0.0);
        #pragma omp parallel for collapse(2) schedule(static)
        for (size_t z = 0; z < lz; ++z)
            for (size_t y = 0; y < ly; ++y) {
                Real* row = &hostPad[idx3(1, y + 1, z + 1, padX, padY)];
                for (size_t x = 0; x < lx; ++x) {
                    const size_t gx = start[0] + x, gy = start[1] + y, gz = start[2] + z;
                    row[x] = (idx3(gx, gy, gz, nx, ny) % 19) * 1.0;
                }
            }
        CUDA_CHECK(cudaMemcpyAsync(dBuf[0], hostPad.data(), padNum * sizeof(Real),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    // Zero the alternate buffer so no uninitialised data is ever read.
    CUDA_CHECK(cudaMemsetAsync(dBuf[1], 0, padNum * sizeof(Real), stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // --- Halo exchange helpers ---------------------------------------------
    auto launchFace = [&](auto kernel, const Real* src, Real* dst, int d, int s) {
        const size_t n = faceNum[d];
        const unsigned threads = 256;
        const size_t blocks = (n + threads - 1) / threads;
        kernel<<<(unsigned)blocks, threads, 0, stream>>>(
            src, dst, d, s, (int)lx, (int)ly, (int)lz, (int)padX, (int)padY, n);
    };
    // Pack the six faces of `src` (device) into pinned send buffers.
    auto packSendFaces = [&](const Real* src) {
        for (int d = 0; d < 3; ++d) {
            if (faceNum[d] == 0) continue;
            for (int s = 0; s < 2; ++s) {
                if (hSend[d][s] == nullptr) continue;
                launchFace(faceKernel<false>, src, dSend[d][s], d, s);
                CUDA_CHECK(cudaMemcpyAsync(hSend[d][s], dSend[d][s],
                                           faceNum[d] * sizeof(Real),
                                           cudaMemcpyDeviceToHost, stream));
            }
        }
    };

    // Unpack received pinned faces into the ghost planes of `dst` (device).
    auto unpackRecvFaces = [&](Real* dst) {
        for (int d = 0; d < 3; ++d) {
            if (faceNum[d] == 0) continue;
            for (int s = 0; s < 2; ++s) {
                if (hRecv[d][s] == nullptr) continue;
                CUDA_CHECK(cudaMemcpyAsync(dRecv[d][s], hRecv[d][s],
                                           faceNum[d] * sizeof(Real),
                                           cudaMemcpyHostToDevice, stream));
                launchFace(faceKernel<true>, dRecv[d][s], dst, d, s);
            }
        }
    };

    if (isRoot) printf("Running stencil computation...\n");
    MPI_Barrier(cart);
    const auto tStart = std::chrono::high_resolution_clock::now();

    int cur = 0; // index of current input buffer in dBuf[]
    const dim3 block(32, 8, 1);
    const dim3 grid((unsigned)std::max<size_t>(1, (lx + block.x - 1) / block.x),
                    (unsigned)std::max<size_t>(1, (ly + block.y - 1) / block.y),
                    (unsigned)std::max<size_t>(1, std::min<size_t>(lz, 65535)));

    for (int iter = 0; iter < iterations; ++iter) {
        Real* inBuf = dBuf[cur];
        Real* outBuf = dBuf[cur ^ 1];

        // Interior rectangle needs no ghost cells: it can run on the
        // compute stream while faces are packed / exchanged.
        const bool useOverlap = (lz <= 65535);
        const int rx0 = (dims[0] > 1 && coords[0] > 0) ? 1 : 0;
        const int rx1 = (dims[0] > 1 && coords[0] < dims[0] - 1) ? (int)lx - 1 : (int)lx;
        const int ry0 = (dims[1] > 1 && coords[1] > 0) ? 1 : 0;
        const int ry1 = (dims[1] > 1 && coords[1] < dims[1] - 1) ? (int)ly - 1 : (int)ly;
        const int rz0 = (dims[2] > 1 && coords[2] > 0) ? 1 : 0;
        const int rz1 = (dims[2] > 1 && coords[2] < dims[2] - 1) ? (int)lz - 1 : (int)lz;
        const bool rectFull = (rx0 == 0 && ry0 == 0 && rz0 == 0 &&
                               rx1 == (int)lx && ry1 == (int)ly && rz1 == (int)lz);
        auto launchStencil = [&](int mode, size_t zBase, size_t zChunk, int crz0, int crz1, cudaStream_t st) {
            dim3 g2 = grid; g2.z = (unsigned)zChunk;
            const size_t slabOff = zBase * padX * padY;
            stencilKernel<<<g2, block, 0, st>>>(
                inBuf + slabOff, outBuf + slabOff, (int)lx, (int)ly, (int)zChunk,
                (int)padX, (int)padY,
                (int)start[0], (int)start[1], (int)(start[2] + zBase),
                (int)nx, (int)ny, (int)nz, mode, rx0, rx1, ry0, ry1, crz0, crz1);
        };
        // Previous border kernel (compute stream) must finish before this
        // iteration's pack reads its output buffer on the comm stream.
        if (iter > 0) CUDA_CHECK(cudaStreamWaitEvent(stream, evDone, 0));
        if (useOverlap && localNum > 0)
            launchStencil(0, 0, lz, rz0, rz1, computeStream);

        // 1) Pack faces on the GPU and copy them to pinned host buffers.
        packSendFaces(inBuf);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // 2) Exchange halos between neighbouring ranks.
        {
            MPI_Request reqs[12];
            int nreq = 0;
            for (int d = 0; d < 3; ++d) {
                if (faceNum[d] == 0) continue;
                for (int s = 0; s < 2; ++s) {
                    const int nbr = (s == 0 ? nbrLo[d] : nbrHi[d]);
                    if (nbr == MPI_PROC_NULL) continue;
                    // Send tag encodes our side; receive tag encodes the
                    // peer's (mirrored) side, matching its send tag.
                    MPI_Irecv(hRecv[d][s], (int)faceNum[d], MPI_DOUBLE, nbr, 100 + d * 10 + (s ^ 1), cart, &reqs[nreq++]);
                    MPI_Isend(hSend[d][s], (int)faceNum[d], MPI_DOUBLE, nbr, 100 + d * 10 + s, cart, &reqs[nreq++]);
                }
            }
            if (nreq > 0) MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
        }

        // 3) Unpack halos, then compute the border shell (or everything
        //    when overlap is not used) after the comm stream completes.
        unpackRecvFaces(inBuf);
        if (localNum > 0) {
            CUDA_CHECK(cudaEventRecord(evComm, stream));
            CUDA_CHECK(cudaStreamWaitEvent(computeStream, evComm, 0));
            if (useOverlap) {
                if (!rectFull) launchStencil(1, 0, lz, rz0, rz1, computeStream);
            } else if (lz <= 65535) {
                launchStencil(2, 0, lz, rz0, rz1, computeStream);
            } else {
                for (size_t zBase = 0; zBase < lz; zBase += 65535) {
                    const size_t zChunk = std::min<size_t>(lz - zBase, 65535);
                    launchStencil(2, zBase, zChunk, 0, (int)zChunk, computeStream);
                }
            }
        }
        CUDA_CHECK(cudaEventRecord(evDone, computeStream));
        cur ^= 1;
    }

    MPI_Barrier(cart);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaStreamSynchronize(computeStream));
    const auto tEnd = std::chrono::high_resolution_clock::now();
    const double localSecs = std::chrono::duration<double>(tEnd - tStart).count();
    double secs = 0.0;
    MPI_Reduce(&localSecs, &secs, 1, MPI_DOUBLE, MPI_MAX, 0, cart);

    if (isRoot) {
        const long ms = (long)std::llround(secs * 1000.0);
        printf("Computation time: %ld ms\n", ms);
        const double interior = (nx >= 2 && ny >= 2 && nz >= 2)
            ? (double)(nx - 2) * (ny - 2) * (nz - 2) : 0.0;
        const double cellUpdates = interior * (double)iterations;
        const double mcups = (secs > 0.0) ? cellUpdates / secs / 1e6 : 0.0;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
    }

    // --- Gather the full grid on rank 0 if needed --------------------------
    std::vector<Real> fullGrid;
    int exitCode = 0;
    if (printResults || validate) {
        // Local interior, contiguous, via device padded buffer (download
        // padded volume once, then extract rows with OpenMP).
        std::vector<Real> hostPad(padNum);
        CUDA_CHECK(cudaMemcpy(hostPad.data(), dBuf[cur], padNum * sizeof(Real),
                              cudaMemcpyDeviceToHost));
        std::vector<Real> hostLocal(localNum);
        #pragma omp parallel for collapse(2) schedule(static)
        for (size_t z = 0; z < lz; ++z)
            for (size_t y = 0; y < ly; ++y) {
                const Real* srcRow = &hostPad[idx3(1, y + 1, z + 1, padX, padY)];
                Real* dstRow = &hostLocal[idx3(0, y, z, lx, ly)];
                std::memcpy(dstRow, srcRow, lx * sizeof(Real));
            }

        if (printResults) {
            // Gatherv all local blocks to rank 0, then scatter each block
            // into its global position (3D decomposition => blocks are not
            // contiguous segments of the global array).
            std::vector<int> counts(nproc), displs(nproc);
            for (int r = 0; r < nproc; ++r) {
                std::array<int, 3> c = {0, 0, 0};
                MPI_Cart_coords(cart, r, 3, c.data());
                size_t dummyS[3], dummyL[3];
                for (int d = 0; d < 3; ++d) partition(G[d], dims[d], c[d], dummyS[d], dummyL[d]);
                counts[r] = (int)(dummyL[0] * dummyL[1] * dummyL[2]);
            }
            displs[0] = 0;
            for (int r = 1; r < nproc; ++r) displs[r] = displs[r - 1] + counts[r - 1];
            std::vector<Real> gathered(isRoot ? (size_t)nx * ny * nz : 0);
            MPI_Gatherv(hostLocal.data(), (int)localNum, MPI_DOUBLE,
                        isRoot ? gathered.data() : nullptr,
                        counts.data(), displs.data(), MPI_DOUBLE, 0, cart);
            if (isRoot) {
                fullGrid.assign((size_t)nx * ny * nz, 0.0);
                for (int r = 0; r < nproc; ++r) {
                    std::array<int, 3> c = {0, 0, 0};
                    MPI_Cart_coords(cart, r, 3, c.data());
                    size_t st[3], ln[3];
                    for (int d = 0; d < 3; ++d) partition(G[d], dims[d], c[d], st[d], ln[d]);
                    const Real* chunk = gathered.data() + displs[r];
                    #pragma omp parallel for collapse(2) schedule(static)
                    for (size_t z = 0; z < ln[2]; ++z)
                        for (size_t y = 0; y < ln[1]; ++y) {
                            const Real* srcRow = chunk + idx3(0, y, z, ln[0], ln[1]);
                            Real* dstRow = &fullGrid[idx3(st[0], st[1] + y, st[2] + z, nx, ny)];
                            std::memcpy(dstRow, srcRow, ln[0] * sizeof(Real));
                        }
                }
            }
        } else if (validate) {
            // Distributed validation with OpenMP reductions (no gather).
            Real mn = std::numeric_limits<Real>::infinity();
            Real mx = -std::numeric_limits<Real>::infinity();
            int bad = 0;
            #pragma omp parallel for reduction(min:mn) reduction(max:mx) reduction(||:bad) schedule(static)
            for (size_t i = 0; i < hostLocal.size(); ++i) {
                const Real v = hostLocal[i];
                if (std::isnan(v) || std::isinf(v)) bad = 1;
                mn = std::min(mn, v);
                mx = std::max(mx, v);
            }
            int badG = 0;
            Real mnG = 0, mxG = 0;
            MPI_Allreduce(&bad, &badG, 1, MPI_INT, MPI_LOR, cart);
            MPI_Allreduce(&mn, &mnG, 1, MPI_DOUBLE, MPI_MIN, cart);
            MPI_Allreduce(&mx, &mxG, 1, MPI_DOUBLE, MPI_MAX, cart);
            if (isRoot) {
                printf("Validating result...\n");
                if (badG) printf("Validation failed: found NaN or Inf value\n");
                printf("Value range: [%.6f, %.6f]\n", mnG, mxG);
                if (mxG > 1e6 || mnG < -1e6)
                    printf("Validation failed: values out of expected range\n");
            }
            const bool ok = !badG && !(mxG > 1e6 || mnG < -1e6);
            if (isRoot) printf("Validation: %s\n", ok ? "PASSED" : "FAILED");
            exitCode = ok ? 0 : 1;
        }
    }

    if (printResults && isRoot) print_results(fullGrid, "Grid");

    if (validate && printResults) {
        if (isRoot) {
            printf("Validating result...\n");
            const bool valid = validateResult(fullGrid, nx, ny, nz);
            printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
            exitCode = valid ? 0 : 1;
        }
        MPI_Bcast(&exitCode, 1, MPI_INT, 0, cart);
    }

    // --- Cleanup -------------------------------------------------------------
    for (int d = 0; d < 3; ++d)
        for (int s = 0; s < 2; ++s) {
            if (hSend[d][s]) cudaFreeHost(hSend[d][s]);
            if (hRecv[d][s]) cudaFreeHost(hRecv[d][s]);
            if (dSend[d][s]) cudaFree(dSend[d][s]);
            if (dRecv[d][s]) cudaFree(dRecv[d][s]);
        }
    cudaFree(dBuf[0]);
    cudaFree(dBuf[1]);
    cudaStreamDestroy(stream);
    cudaStreamDestroy(computeStream);
    cudaEventDestroy(evComm);
    cudaEventDestroy(evDone);
    MPI_Comm_free(&cart);
    MPI_Finalize();
    return exitCode;
}
