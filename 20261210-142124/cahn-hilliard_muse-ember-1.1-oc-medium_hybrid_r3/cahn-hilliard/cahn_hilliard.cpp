// Cahn-Hilliard phase separation benchmark -- hybrid MPI + OpenMP + CUDA.
//
// Parallel strategy
// -----------------
// * MPI: 1-D slab decomposition of the grid along its longest axis.  Each
//   rank owns a contiguous slab and exchanges one ghost plane on each side
//   of the slab with its neighbours before every stencil stage
//   (compute-leg: Laplacian(c)); the same exchange is repeated for mu.
//   MPI_CUDA support is not assumed: halo planes are staged through pinned
//   host buffers (device -> pinned -> MPI -> pinned -> device).
// * CUDA: one rank per GPU (device = rank % deviceCount).  All stencil
//   work runs in kernels on the owned slab, which is stored in a padded
//   device array with one ghost plane per decomposed face.  Ghost planes
//   on global boundaries replicate the edge plane, exactly matching the
//   clamped boundary conditions of the sequential code.
// * Overlap: the slab is split into an interior part (does not need ghost
//   data) and boundary planes.  Packing / D2H copies run on a copy stream
//   while the interior kernel runs on the compute stream; the MPI exchange
//   happens concurrently with the interior compute, and the boundary
//   kernels are launched on the compute stream after a stream event.
// * OpenMP: host threads initialise the concentration field (exact
//   arithmetic of the sequential initialiser), scatter the gathered
//   result on rank 0, and compute the validation reductions.
//
// The program unconditionally uses MPI + OpenMP + CUDA (no serial or
// single-device fallback paths), and preserves the arithmetic of the
// original code (same expressions, --fmad=false, no fast-math).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>
#include <mpi.h>
#include <omp.h>

#include "../common/results_output.hpp"

#define CUDA_CHECK(call)                                                            \
    do {                                                                            \
        cudaError_t err_ = (call);                                                  \
        if (err_ != cudaSuccess) {                                                  \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,      \
                         cudaGetErrorString(err_));                                 \
            std::abort();                                                           \
        }                                                                           \
    } while (0)

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------

// Padded strides for a local slab of owned size (lx,ly,lz).
__device__ __forceinline__ size_t padIdx(int px, int py, int pz, int sx, int sxy) {
    return static_cast<size_t>(pz) * sxy + static_cast<size_t>(py) * sx + px;
}

// Laplacian of f at owned cell (x,y,z) of a padded slab.  pt_* are the
// neighbour padded coordinates along each axis (already clamped for the
// non-decomposed axes, ghost indices for the decomposed axis), p_* the
// centre padded coordinates.  invdx2 etc. are 1/(d*d) (=1 here, exact).
__device__ __forceinline__ double laplacianAt(const double* __restrict__ f,
                                               int cx, int cy, int cz,
                                               int xlo, int xhi,
                                               int ylo, int yhi,
                                               int zlo, int zhi,
                                               int sx, int sxy,
                                               double invdx2, double invdy2, double invdz2) {
    const double c = f[padIdx(cx, cy, cz, sx, sxy)];
    const double cxx = (f[padIdx(xhi, cy, cz, sx, sxy)] + f[padIdx(xlo, cy, cz, sx, sxy)] - 2.0 * c) * invdx2;
    const double cyy = (f[padIdx(cx, yhi, cz, sx, sxy)] + f[padIdx(cx, ylo, cz, sx, sxy)] - 2.0 * c) * invdy2;
    const double czz = (f[padIdx(cx, cy, zhi, sx, sxy)] + f[padIdx(cx, cy, zlo, sx, sxy)] - 2.0 * c) * invdz2;
    return cxx + cyy + czz;
}

// Neighbour padded coordinates for owned coordinate `c` along an axis of
// owned length `l`: along the decomposed axis the ghost plane is a real
// padded cell; along the global axes the boundary is clamped (replicated).
__device__ __forceinline__ void neighCoords(int c, int l, bool decomposed, int& lo, int& hi) {
    if (decomposed) {
        lo = c;       // (c-1)+1 in padded coords
        hi = c + 2;   // (c+1)+1
    } else {
        lo = (c > 0 ? c - 1 : 0) + 1;
        hi = (c < l - 1 ? c + 1 : l - 1) + 1;
    }
}

// Chemical-potential kernel.  Computes mu for owned cells whose thread
// coordinates are (lx,ly,lz) = thread index + offsets (off*), restricted
// to the launched extent; offsets select the interior slab or one
// boundary plane along the decomposed axis.
__global__ void computeMuKernel(double* __restrict__ mu,
                                const double* __restrict__ c,
                                int lx, int ly, int lz,
                                int axis,  // 0=X, 1=Y, 2=Z (decomposed)
                                int offx, int offy, int offz,
                                double invdx2, double invdy2, double invdz2,
                                double gamma, double e_AA, double e_BB, double e_AB) {
    const int x = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x + offx;
    const int y = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y + offy;
    const int z = static_cast<int>(blockIdx.z) * blockDim.z + threadIdx.z + offz;
    if (x >= lx || y >= ly || z >= lz) return;

    const int sx = lx + 2;
    const int sy = ly + 2;
    const int sxy = sx * sy;

    int xlo, xhi, ylo, yhi, zlo, zhi;
    neighCoords(x, lx, axis == 0, xlo, xhi);
    neighCoords(y, ly, axis == 1, ylo, yhi);
    neighCoords(z, lz, axis == 2, zlo, zhi);

    const int px = x + 1, py = y + 1, pz = z + 1;
    const size_t idx = padIdx(px, py, pz, sx, sxy);
    const double cv = c[idx];
    const double lap = laplacianAt(c, px, py, pz, xlo, xhi, ylo, yhi, zlo, zhi,
                                   sx, sxy, invdx2, invdy2, invdz2);
    mu[idx] = 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB)
             + 3.0 * cv + cv * cv * cv
             - gamma * lap;
}

// Concentration update kernel: cnew = cold + dt*D * Laplacian(mu).
__global__ void updateKernel(double* __restrict__ cnew,
                             const double* __restrict__ cold,
                             const double* __restrict__ mu,
                             int lx, int ly, int lz,
                             int axis,
                             int offx, int offy, int offz,
                             double invdx2, double invdy2, double invdz2,
                             double dtD) {
    const int x = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x + offx;
    const int y = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y + offy;
    const int z = static_cast<int>(blockIdx.z) * blockDim.z + threadIdx.z + offz;
    if (x >= lx || y >= ly || z >= lz) return;

    const int sx = lx + 2;
    const int sy = ly + 2;
    const int sxy = sx * sy;

    int xlo, xhi, ylo, yhi, zlo, zhi;
    neighCoords(x, lx, axis == 0, xlo, xhi);
    neighCoords(y, ly, axis == 1, ylo, yhi);
    neighCoords(z, lz, axis == 2, zlo, zhi);

    const int px = x + 1, py = y + 1, pz = z + 1;
    const size_t idx = padIdx(px, py, pz, sx, sxy);
    const double lap = laplacianAt(mu, px, py, pz, xlo, xhi, ylo, yhi, zlo, zhi,
                                   sx, sxy, invdx2, invdy2, invdz2);
    cnew[idx] = cold[idx] + dtD * lap;
}

// Decode a face element index into owned (x,y,z) with the decomposed-axis
// coordinate fixed to `edge`.
__device__ __forceinline__ void decodeFace(int idx, int axis, int edge,
                                           int lx, int ly, int /*lz*/,
                                           int& x, int& y, int& z) {
    if (axis == 0) {          // face spanned by (y,z)
        y = idx % ly; z = idx / ly; x = edge;
    } else if (axis == 1) {   // face spanned by (x,z)
        x = idx % lx; z = idx / lx; y = edge;
    } else {                  // face spanned by (x,y)
        x = idx % lx; y = idx / lx; z = edge;
    }
}

// Pack one decomposed-axis face (the owned edge plane) into a contiguous
// staging buffer.
__global__ void packFaceKernel(double* __restrict__ stage,
                               const double* __restrict__ f,
                               int lx, int ly, int lz, int axis, int edge) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int face = (axis == 0) ? ly * lz : (axis == 1) ? lx * lz : lx * ly;
    if (idx >= face) return;
    int x, y, z;
    decodeFace(idx, axis, edge, lx, ly, lz, x, y, z);
    const int sx = lx + 2;
    stage[idx] = f[padIdx(x + 1, y + 1, z + 1, sx, sx * (ly + 2))];
}

// Unpack a contiguous staging buffer into the ghost plane on one side
// (side=0: low ghost, side=1: high ghost) of the decomposed axis.  When
// srcIsEdge is true the source is the replicated owned edge plane in the
// same padded array (global-boundary clamp); src is then ignored.
__global__ void unpackFaceKernel(double* __restrict__ f,
                                 const double* __restrict__ stage,
                                 int lx, int ly, int lz, int axis, int side,
                                 bool srcIsEdge) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int face = (axis == 0) ? ly * lz : (axis == 1) ? lx * lz : lx * ly;
    if (idx >= face) return;
    const int laxis = (axis == 0) ? lx : (axis == 1) ? ly : lz;
    int x, y, z;
    decodeFace(idx, axis, 0, lx, ly, lz, x, y, z);
    if (axis == 0) x = (side == 0) ? -1 : laxis;
    else if (axis == 1) y = (side == 0) ? -1 : laxis;
    else z = (side == 0) ? -1 : laxis;

    const int sx = lx + 2;
    const int sxy = sx * (ly + 2);
    double v;
    if (srcIsEdge) {
        int ex = x, ey = y, ez = z;
        if (axis == 0) ex = (side == 0) ? 0 : lx - 1;
        else if (axis == 1) ey = (side == 0) ? 0 : ly - 1;
        else ez = (side == 0) ? 0 : lz - 1;
        v = f[padIdx(ex + 1, ey + 1, ez + 1, sx, sxy)];
    } else {
        v = stage[idx];
    }
    f[padIdx(x + 1, y + 1, z + 1, sx, sxy)] = v;
}

// Copy the owned slab into a contiguous buffer in (z,y,x) order.
__global__ void copyOwnedKernel(double* __restrict__ dst,
                                const double* __restrict__ f,
                                int lx, int ly, int lz) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int vol = lx * ly * lz;
    if (idx >= vol) return;
    const int x = idx % lx;
    const int y = (idx / lx) % ly;
    const int z = idx / (lx * ly);
    const int sx = lx + 2;
    dst[idx] = f[padIdx(x + 1, y + 1, z + 1, sx, sx * (ly + 2))];
}

// ---------------------------------------------------------------------------
// Host-side launch helpers
// ---------------------------------------------------------------------------

struct Slab {
    int axis = 2;                 // decomposed axis: 0=X,1=Y,2=Z
    int L[3] = {0, 0, 0};         // owned lengths per axis
    int off[3] = {0, 0, 0};       // global offset of owned slab
    int laxis() const { return L[axis]; }
    int face() const {            // elements in one decomposed-axis face
        return (axis == 0) ? L[1] * L[2] : (axis == 1) ? L[0] * L[2] : L[0] * L[1];
    }
    size_t localVol() const { return static_cast<size_t>(L[0]) * L[1] * L[2]; }
    size_t paddedVol() const {
        return static_cast<size_t>(L[0] + 2) * (L[1] + 2) * (L[2] + 2);
    }
};

inline dim3 block3() { return dim3(16, 16, 1); }

// One stencil stage (mu or update) with halo exchange overlapped with the
// interior compute.  `field` holds the padded input whose ghost planes
// must be refreshed before the boundary cells are computed.
struct StageCtx {
    cudaStream_t computeStream = nullptr;
    cudaStream_t copyStream = nullptr;
    cudaEvent_t copyDone = nullptr;
    double *stageSendLo = nullptr, *stageSendHi = nullptr;   // device staging
    double *stageRecvLo = nullptr, *stageRecvHi = nullptr;
    double *pinSendLo = nullptr, *pinSendHi = nullptr;       // pinned host
    double *pinRecvLo = nullptr, *pinRecvHi = nullptr;
    int prevRank = MPI_PROC_NULL;
    int nextRank = MPI_PROC_NULL;
};

StageCtx makeStageCtx(int faceElems, int prevRank, int nextRank) {
    StageCtx ctx;
    ctx.prevRank = prevRank;
    ctx.nextRank = nextRank;
    CUDA_CHECK(cudaStreamCreate(&ctx.computeStream));
    CUDA_CHECK(cudaStreamCreate(&ctx.copyStream));
    CUDA_CHECK(cudaEventCreateWithFlags(&ctx.copyDone, cudaEventDisableTiming));
    const size_t bytes = static_cast<size_t>(std::max(faceElems, 1)) * sizeof(double);
    CUDA_CHECK(cudaMalloc(&ctx.stageSendLo, bytes));
    CUDA_CHECK(cudaMalloc(&ctx.stageSendHi, bytes));
    CUDA_CHECK(cudaMalloc(&ctx.stageRecvLo, bytes));
    CUDA_CHECK(cudaMalloc(&ctx.stageRecvHi, bytes));
    CUDA_CHECK(cudaMallocHost(&ctx.pinSendLo, bytes));
    CUDA_CHECK(cudaMallocHost(&ctx.pinSendHi, bytes));
    CUDA_CHECK(cudaMallocHost(&ctx.pinRecvLo, bytes));
    CUDA_CHECK(cudaMallocHost(&ctx.pinRecvHi, bytes));
    return ctx;
}

void freeStageCtx(StageCtx& ctx) {
    cudaFree(ctx.stageSendLo); cudaFree(ctx.stageSendHi);
    cudaFree(ctx.stageRecvLo); cudaFree(ctx.stageRecvHi);
    cudaFreeHost(ctx.pinSendLo); cudaFreeHost(ctx.pinSendHi);
    cudaFreeHost(ctx.pinRecvLo); cudaFreeHost(ctx.pinRecvHi);
    cudaEventDestroy(ctx.copyDone);
    cudaStreamDestroy(ctx.computeStream);
    cudaStreamDestroy(ctx.copyStream);
}

// Launch pack kernels (on copyStream) for both edge planes of `field`.
void packEdges(StageCtx& ctx, const Slab& s, const double* field) {
    const int face = s.face();
    const int la = s.laxis();
    dim3 block(256);
    dim3 grid((face + 255) / 256);
    packFaceKernel<<<grid, block, 0, ctx.copyStream>>>(ctx.stageSendLo, field,
                                                       s.L[0], s.L[1], s.L[2], s.axis, 0);
    packFaceKernel<<<grid, block, 0, ctx.copyStream>>>(ctx.stageSendHi, field,
                                                       s.L[0], s.L[1], s.L[2], s.axis, la - 1);
    CUDA_CHECK(cudaMemcpyAsync(ctx.pinSendLo, ctx.stageSendLo, (size_t)face * sizeof(double),
                               cudaMemcpyDeviceToHost, ctx.copyStream));
    CUDA_CHECK(cudaMemcpyAsync(ctx.pinSendHi, ctx.stageSendHi, (size_t)face * sizeof(double),
                               cudaMemcpyDeviceToHost, ctx.copyStream));
}

// Exchange pinned halo planes with neighbours via MPI (blocking point to
// point using non-blocking sends/receives).  Low face -> prev (tag 101),
// prev's high face -> our low, high face -> next (tag 102), next's low
// face -> our high.
void exchangeHalos(StageCtx& ctx, int faceElems) {
    MPI_Request reqs[4];
    int nreq = 0;
    const MPI_Comm comm = MPI_COMM_WORLD;
    if (ctx.prevRank != MPI_PROC_NULL) {
        MPI_Isend(ctx.pinSendLo, faceElems, MPI_DOUBLE, ctx.prevRank, 101, comm, &reqs[nreq++]);
        MPI_Irecv(ctx.pinRecvLo, faceElems, MPI_DOUBLE, ctx.prevRank, 102, comm, &reqs[nreq++]);
    }
    if (ctx.nextRank != MPI_PROC_NULL) {
        MPI_Isend(ctx.pinSendHi, faceElems, MPI_DOUBLE, ctx.nextRank, 102, comm, &reqs[nreq++]);
        MPI_Irecv(ctx.pinRecvHi, faceElems, MPI_DOUBLE, ctx.nextRank, 101, comm, &reqs[nreq++]);
    }
    if (nreq > 0) MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
}

// Install received ghost planes (or replicate edge planes at global
// boundaries) on copyStream.
void installGhosts(StageCtx& ctx, const Slab& s, double* field) {
    const int face = s.face();
    dim3 block(256);
    dim3 grid((face + 255) / 256);
    if (ctx.prevRank != MPI_PROC_NULL) {
        CUDA_CHECK(cudaMemcpyAsync(ctx.stageRecvLo, ctx.pinRecvLo,
                                   (size_t)face * sizeof(double),
                                   cudaMemcpyHostToDevice, ctx.copyStream));
        unpackFaceKernel<<<grid, block, 0, ctx.copyStream>>>(
            field, ctx.stageRecvLo, s.L[0], s.L[1], s.L[2], s.axis, 0, false);
    } else {
        unpackFaceKernel<<<grid, block, 0, ctx.copyStream>>>(
            field, nullptr, s.L[0], s.L[1], s.L[2], s.axis, 0, true);
    }
    if (ctx.nextRank != MPI_PROC_NULL) {
        CUDA_CHECK(cudaMemcpyAsync(ctx.stageRecvHi, ctx.pinRecvHi,
                                   (size_t)face * sizeof(double),
                                   cudaMemcpyHostToDevice, ctx.copyStream));
        unpackFaceKernel<<<grid, block, 0, ctx.copyStream>>>(
            field, ctx.stageRecvHi, s.L[0], s.L[1], s.L[2], s.axis, 1, false);
    } else {
        unpackFaceKernel<<<grid, block, 0, ctx.copyStream>>>(
            field, nullptr, s.L[0], s.L[1], s.L[2], s.axis, 1, true);
    }
    CUDA_CHECK(cudaEventRecord(ctx.copyDone, ctx.copyStream));
    CUDA_CHECK(cudaStreamWaitEvent(ctx.computeStream, ctx.copyDone, 0));
}

// Launch the interior chunk (axis coordinate in [1, laxis-1)), optionally,
// plus the two boundary planes through `launchOne(ext,off,stream)`.
template <typename F>
void launchInteriorAndBoundary(const Slab& s, F&& launchOne, cudaStream_t stream,
                               bool includeInterior) {
    const int la = s.laxis();
    const int ax = s.axis;
    if (includeInterior && la > 2) {
        int ext[3] = {s.L[0], s.L[1], s.L[2]};
        int offv[3] = {0, 0, 0};
        ext[ax] = la - 2;
        offv[ax] = 1;
        launchOne(ext, offv, stream);
    }
    // boundary planes (low/high along decomposed axis; unique if la==1)
    for (int e = 0; e < 2; ++e) {
        const int edge = (e == 0) ? 0 : la - 1;
        if (e == 1 && la == 1) continue;
        int ext[3] = {s.L[0], s.L[1], s.L[2]};
        int offv[3] = {0, 0, 0};
        ext[ax] = 1;
        offv[ax] = edge;
        launchOne(ext, offv, stream);
    }
}

// ---------------------------------------------------------------------------
// Initialisation (OpenMP) -- identical arithmetic to the sequential code
// ---------------------------------------------------------------------------

// OpenMP threads per MPI rank: honour OMP_NUM_THREADS if set, otherwise
// share the machine's cores between ranks (capped) to avoid oversubscription.
int ompThreadsPerRank(int mpiSize) {
    if (const char* e = std::getenv("OMP_NUM_THREADS")) {
        int v = std::atoi(e);
        if (v > 0) return v;
    }
    int per = omp_get_num_procs() / std::max(mpiSize, 1);
    if (per < 1) per = 1;
    return std::min(per, 32);
}

void initializeSlab(std::vector<double>& padded, const Slab& s,
                    size_t nx, size_t ny, size_t nz, int nthreads) {
    const size_t vol = nx * ny * nz;
    const int sx = s.L[0] + 2;
    const size_t sxy = static_cast<size_t>(sx) * (s.L[1] + 2);
    std::fill(padded.begin(), padded.end(), 0.0);

#pragma omp parallel for collapse(2) schedule(static) num_threads(nthreads)
    for (int lz = 0; lz < s.L[2]; ++lz) {
        for (int ly = 0; ly < s.L[1]; ++ly) {
            const size_t gz = static_cast<size_t>(s.off[2] + lz);
            const size_t gy = static_cast<size_t>(s.off[1] + ly);
            for (int lx = 0; lx < s.L[0]; ++lx) {
                const size_t gx = static_cast<size_t>(s.off[0] + lx);
                const size_t linear_id = gz * (nx * ny) + gy * nx + gx;
                const double pseudo =
                    ((((linear_id + 1) * 1299709) % vol) / static_cast<double>(vol));
                padded[static_cast<size_t>(lz + 1) * sxy +
                       static_cast<size_t>(ly + 1) * sx + (lx + 1)] =
                    -1.0 + 2.0 * pseudo;
            }
        }
    }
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
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const bool isRoot = (rank == 0);

    size_t nx = 64;
    size_t ny = 0;
    size_t nz = 0;
    int iterations = 20;
    bool validate = false;
    bool printResults = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-x") == 0 && i + 1 < argc) {
            nx = static_cast<size_t>(atoi(argv[++i]));
        } else if (strcmp(argv[i], "-y") == 0 && i + 1 < argc) {
            ny = static_cast<size_t>(atoi(argv[++i]));
        } else if (strcmp(argv[i], "-z") == 0 && i + 1 < argc) {
            nz = static_cast<size_t>(atoi(argv[++i]));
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

    if (isRoot) {
        printf("Cahn-Hilliard Phase Separation Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Time steps: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    const double dx = 1.0, dy = 1.0, dz = 1.0;
    const double dt = 0.01;
    const double e_AA = -(2.0 / 9.0);
    const double e_BB = -(2.0 / 9.0);
    const double e_AB = (2.0 / 9.0);
    const double gamma = 0.5;
    const double D = 1.0;
    const double invdx2 = 1.0 / (dx * dx);
    const double invdy2 = 1.0 / (dy * dy);
    const double invdz2 = 1.0 / (dz * dz);
    const double dtD = dt * D;

    const size_t gridSize = nx * ny * nz;

    // ---- MPI slab decomposition along the longest axis -------------------
    const size_t dims[3] = {nx, ny, nz};
    // Longest axis; ties prefer Z (contiguous halo planes), then Y, then X.
    int axis = 0;
    for (int a = 1; a < 3; ++a)
        if (dims[a] >= dims[axis]) axis = a;
    const int effSize = static_cast<int>(std::min<size_t>(dims[axis], static_cast<size_t>(size)));
    const bool active = rank < effSize;

    Slab slab;
    slab.axis = axis;
    slab.L[0] = static_cast<int>(nx);
    slab.L[1] = static_cast<int>(ny);
    slab.L[2] = static_cast<int>(nz);
    std::vector<int> allLocalLens;
    if (active) {
        const int len = static_cast<int>(dims[axis]);
        const int base = len / effSize;
        const int rem = len % effSize;
        const int mylen = base + (rank < rem ? 1 : 0);
        const int mystart = rank * base + std::min(rank, rem);
        slab.off[axis] = mystart;
        slab.L[axis] = mylen;
    }
    // Per-rank local lengths (for the final gather, incl. inactive ranks).
    allLocalLens.assign(static_cast<size_t>(size), 0);
    {
        const int len = static_cast<int>(dims[axis]);
        const int base = len / effSize;
        const int rem = len % effSize;
        for (int r = 0; r < effSize; ++r)
            allLocalLens[static_cast<size_t>(r)] = base + (r < rem ? 1 : 0);
    }

    std::vector<double> hostLocal;   // owned cells, contiguous (z,y,x) order
    double localMin = 1e300, localMax = -1e300;  // neutral for Allreduce
    int localBad = 0;
    long localElapsedMs = 0;

    if (active) {
        // ---- CUDA device selection: one rank per GPU, round-robin --------
        int devCount = 0;
        CUDA_CHECK(cudaGetDeviceCount(&devCount));
        if (devCount <= 0) {
            std::fprintf(stderr, "No CUDA devices available\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        CUDA_CHECK(cudaSetDevice(rank % devCount));

        const size_t padVol = slab.paddedVol();
        const size_t pbytes = padVol * sizeof(double);

        double *dCold = nullptr, *dCnew = nullptr, *dMu = nullptr;
        CUDA_CHECK(cudaMalloc(&dCold, pbytes));
        CUDA_CHECK(cudaMalloc(&dCnew, pbytes));
        CUDA_CHECK(cudaMalloc(&dMu, pbytes));

        StageCtx ctx = makeStageCtx(slab.face(), rank > 0 ? rank - 1 : MPI_PROC_NULL,
                                    rank < effSize - 1 ? rank + 1 : MPI_PROC_NULL);

        // ---- Initialise on the host with OpenMP, then upload -------------
        std::vector<double> hostPad(padVol);
        initializeSlab(hostPad, slab, nx, ny, nz, ompThreadsPerRank(size));
        CUDA_CHECK(cudaMemcpy(dCold, hostPad.data(), pbytes, cudaMemcpyHostToDevice));
        hostPad.clear();
        hostPad.shrink_to_fit();

        auto launchMu = [&](const int ext[3], const int offv[3], cudaStream_t st) {
            dim3 block = block3();
            dim3 grid((ext[0] + (int)block.x - 1) / (int)block.x,
                      (ext[1] + (int)block.y - 1) / (int)block.y,
                      (ext[2] + (int)block.z - 1) / (int)block.z);
            computeMuKernel<<<grid, block, 0, st>>>(dMu, dCold, slab.L[0], slab.L[1], slab.L[2],
                                                    axis, offv[0], offv[1], offv[2],
                                                    invdx2, invdy2, invdz2,
                                                    gamma, e_AA, e_BB, e_AB);
        };
        auto launchUpd = [&](const int ext[3], const int offv[3], cudaStream_t st) {
            dim3 block = block3();
            dim3 grid((ext[0] + (int)block.x - 1) / (int)block.x,
                      (ext[1] + (int)block.y - 1) / (int)block.y,
                      (ext[2] + (int)block.z - 1) / (int)block.z);
            updateKernel<<<grid, block, 0, st>>>(dCnew, dCold, dMu, slab.L[0], slab.L[1], slab.L[2],
                                                 axis, offv[0], offv[1], offv[2],
                                                 invdx2, invdy2, invdz2, dtD);
        };

        CUDA_CHECK(cudaStreamSynchronize(ctx.computeStream));
        if (isRoot) printf("Initializing concentration field...\n");
        MPI_Barrier(MPI_COMM_WORLD);
        if (isRoot) printf("Running Cahn-Hilliard simulation...\n");

        auto start = std::chrono::high_resolution_clock::now();

        for (int t = 0; t < iterations; ++t) {
            // Stage 1: mu from c (halo of c, then halo of mu handled below).
            packEdges(ctx, slab, dCold);
            // Interior of mu overlaps the halo exchange of c.
            if (slab.laxis() > 2) {
                int ext[3] = {slab.L[0], slab.L[1], slab.L[2]};
                int offv[3] = {0, 0, 0};
                ext[axis] = slab.laxis() - 2;
                offv[axis] = 1;
                launchMu(ext, offv, ctx.computeStream);
            }
            CUDA_CHECK(cudaStreamSynchronize(ctx.copyStream));
            exchangeHalos(ctx, slab.face());
            installGhosts(ctx, slab, dCold);
            launchInteriorAndBoundary(slab,
                [&](const int ext[3], const int offv[3], cudaStream_t st) {
                    launchMu(ext, offv, st);
                }, ctx.computeStream, false);
            CUDA_CHECK(cudaStreamSynchronize(ctx.computeStream));

            // Stage 2: cnew from mu (halo of mu), interior overlaps exchange.
            packEdges(ctx, slab, dMu);
            if (slab.laxis() > 2) {
                int ext[3] = {slab.L[0], slab.L[1], slab.L[2]};
                int offv[3] = {0, 0, 0};
                ext[axis] = slab.laxis() - 2;
                offv[axis] = 1;
                launchUpd(ext, offv, ctx.computeStream);
            }
            CUDA_CHECK(cudaStreamSynchronize(ctx.copyStream));
            exchangeHalos(ctx, slab.face());
            installGhosts(ctx, slab, dMu);
            launchInteriorAndBoundary(slab,
                [&](const int ext[3], const int offv[3], cudaStream_t st) {
                    launchUpd(ext, offv, st);
                }, ctx.computeStream, false);
            CUDA_CHECK(cudaStreamSynchronize(ctx.computeStream));

            std::swap(dCold, dCnew);
        }

        CUDA_CHECK(cudaStreamSynchronize(ctx.computeStream));
        MPI_Barrier(MPI_COMM_WORLD);
        auto end = std::chrono::high_resolution_clock::now();
        localElapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();

        // Copy owned slab to a contiguous host buffer (needed for the final
        // gather / validation on every active rank).
        double* dContig = nullptr;
        CUDA_CHECK(cudaMalloc(&dContig, slab.localVol() * sizeof(double)));
        {
            const int vol = static_cast<int>(slab.localVol());
            dim3 block(256);
            dim3 grid((vol + 255) / 256);
            copyOwnedKernel<<<grid, block, 0, ctx.computeStream>>>(
                dContig, dCold, slab.L[0], slab.L[1], slab.L[2]);
        }
        hostLocal.assign(slab.localVol(), 0.0);
        CUDA_CHECK(cudaMemcpy(hostLocal.data(), dContig,
                              slab.localVol() * sizeof(double),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(dContig));

        freeStageCtx(ctx);
        cudaFree(dCold);
        cudaFree(dCnew);
        cudaFree(dMu);
    } else {
        MPI_Barrier(MPI_COMM_WORLD);  // matches pre-loop barrier
        MPI_Barrier(MPI_COMM_WORLD);  // matches post-loop barrier
    }

    long maxElapsedMs = 0;
    MPI_Reduce(&localElapsedMs, &maxElapsedMs, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    if (isRoot) {
        double cellUpdates = static_cast<double>(gridSize) * iterations;
        double secs = maxElapsedMs / 1000.0;
        double mcups = (secs > 0.0) ? cellUpdates / secs / 1e6 : 0.0;
        printf("Computation time: %ld ms\n", maxElapsedMs);
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
    }

    // ---- Gather the full field on rank 0 (for -r printing) ---------------
    if (printResults || validate) {
        // Local validation statistics with OpenMP reductions.
        if (active && !hostLocal.empty()) {
            double mn = hostLocal[0], mx = hostLocal[0];
            int bad = 0;
#pragma omp parallel for reduction(min : mn) reduction(max : mx) reduction(+ : bad) schedule(static) num_threads(ompThreadsPerRank(size))
            for (size_t i = 0; i < hostLocal.size(); ++i) {
                const double v = hostLocal[i];
                if (std::isnan(v) || std::isinf(v)) ++bad;
                mn = std::min(mn, v);
                mx = std::max(mx, v);
            }
            localMin = mn; localMax = mx; localBad = bad;
        }

        if (printResults && isRoot) {
            std::vector<int> counts(static_cast<size_t>(size), 0);
            std::vector<int> displs(static_cast<size_t>(size), 0);
            size_t total = 0;
            for (int r = 0; r < size; ++r) {
                size_t cnt = 0;
                if (r < effSize) {
                    Slab rs; rs.axis = axis;
                    rs.L[0] = (int)nx; rs.L[1] = (int)ny; rs.L[2] = (int)nz;
                    rs.L[axis] = allLocalLens[static_cast<size_t>(r)];
                    cnt = rs.localVol();
                }
                counts[static_cast<size_t>(r)] = static_cast<int>(cnt);
                displs[static_cast<size_t>(r)] = static_cast<int>(total);
                total += cnt;
            }
            std::vector<double> gathered(total);
            MPI_Gatherv(hostLocal.data(), static_cast<int>(hostLocal.size()), MPI_DOUBLE,
                        gathered.data(), counts.data(), displs.data(), MPI_DOUBLE,
                        0, MPI_COMM_WORLD);

            // Scatter slabs into global (z,y,x) order with OpenMP.
            std::vector<double> cold(gridSize, 0.0);
            const size_t plane = nx * ny;
#pragma omp parallel for schedule(static) num_threads(ompThreadsPerRank(size))
            for (int r = 0; r < size; ++r) {
                if (r >= effSize) continue;
                Slab rs; rs.axis = axis;
                rs.L[0] = (int)nx; rs.L[1] = (int)ny; rs.L[2] = (int)nz;
                rs.L[axis] = allLocalLens[static_cast<size_t>(r)];
                const int len = static_cast<int>(dims[axis]);
                const int base = len / effSize, rem = len % effSize;
                rs.off[axis] = r * base + std::min(r, rem);
                const double* src = gathered.data() + displs[static_cast<size_t>(r)];
                for (int lz = 0; lz < rs.L[2]; ++lz)
                    for (int ly = 0; ly < rs.L[1]; ++ly)
                        for (int lx = 0; lx < rs.L[0]; ++lx) {
                            const size_t gx = static_cast<size_t>(rs.off[0] + lx);
                            const size_t gy = static_cast<size_t>(rs.off[1] + ly);
                            const size_t gz = static_cast<size_t>(rs.off[2] + lz);
                            cold[gz * plane + gy * nx + gx] =
                                src[(static_cast<size_t>(lz) * rs.L[1] + ly) * rs.L[0] + lx];
                        }
            }
            print_results(cold, "Concentration");
        } else if (printResults) {
            MPI_Gatherv(hostLocal.data(), static_cast<int>(hostLocal.size()), MPI_DOUBLE,
                        nullptr, nullptr, nullptr, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        }

        if (validate) {
            double gmin = localMin, gmax = localMax;
            int gbad = localBad;
            MPI_Allreduce(&localMin, &gmin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
            MPI_Allreduce(&localMax, &gmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            MPI_Allreduce(&localBad, &gbad, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
            if (isRoot) {
                printf("Validating result...\n");
                if (gbad > 0) {
                    printf("Validation failed: found NaN or Inf value\n");
                }
                printf("Concentration range: [%.6f, %.6f]\n", gmin, gmax);
                bool ok = (gbad == 0) && !(gmax > 10.0 || gmin < -10.0);
                if (!ok && gbad == 0)
                    printf("Validation failed: values out of expected range\n");
                printf("Validation: %s\n", ok ? "PASSED" : "FAILED");
                MPI_Finalize();
                return ok ? 0 : 1;
            }
            MPI_Finalize();
            return 0;
        }
    }

    MPI_Finalize();
    return 0;
}
