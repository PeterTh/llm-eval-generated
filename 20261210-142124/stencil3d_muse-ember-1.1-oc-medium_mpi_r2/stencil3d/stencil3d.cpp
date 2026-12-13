#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

using Real = double;
static_assert(std::is_same_v<Real, double>);

// Global dims in x,y,z order.
static size_t Gdim[3];

// 1D slab decomposition along one axis (axis = 0:x, 1:y, 2:z).
// Splitting along z gives contiguous nx*ny planes (fast path, no packing).
// For strongly anisotropic grids we split the largest other axis instead,
// still with only one halo layer in the split direction.
static int  g_axis = 2;
static int  g_rank = 0, g_size = 1;
static size_t g_start[3] = {0, 0, 0};  // global start of owned slab
static size_t g_loc[3]   = {0, 0, 0};  // owned extent per axis
static size_t g_pad[3]   = {0, 0, 0};  // padded extent (halo in split axis)
static size_t g_stride[3] = {1, 0, 0}; // strides in padded layout
static size_t g_halo[3]  = {0, 0, 0};  // 1 in split axis (if active), else 0
static int  g_prev = -1, g_next = -1;  // active neighbour ranks, -1 = none
static bool g_active = true;

static inline size_t local_idx(size_t gx, size_t gy, size_t gz) {
    const size_t lx = gx - g_start[0] + g_halo[0];
    const size_t ly = gy - g_start[1] + g_halo[1];
    const size_t lz = gz - g_start[2] + g_halo[2];
    return lz * g_stride[2] + ly * g_stride[1] + lx * g_stride[0];
}

static void setupDecomposition(size_t nx, size_t ny, size_t nz) {
    Gdim[0] = nx; Gdim[1] = ny; Gdim[2] = nz;

    // Prefer z (contiguous planes) unless another axis is much larger.
    const size_t dmax_other = std::max(nx, ny);
    if (nz >= dmax_other || (dmax_other > 0 && nz * 2 >= dmax_other)) {
        g_axis = 2;
    } else if (ny >= nx) {
        g_axis = 1;
    } else {
        g_axis = 0;
    }

    const size_t dim = Gdim[g_axis];
    const size_t base = (g_size > 0) ? dim / (size_t)g_size : dim;
    const size_t rem  = (g_size > 0) ? dim % (size_t)g_size : 0;
    const size_t r = (size_t)g_rank;

    size_t loc = base + (r < rem ? 1 : 0);
    size_t start = r * base + std::min(r, rem);

    for (int a = 0; a < 3; ++a) {
        if (a == g_axis) {
            g_loc[a] = loc;
            g_start[a] = start;
        } else {
            g_loc[a] = Gdim[a];
            g_start[a] = 0;
        }
    }

    const size_t active_count = std::min<size_t>((size_t)g_size, dim);
    g_active = (r < active_count) && loc > 0;
    // A halo layer is only stored when this rank owns data; empty ranks
    // (world larger than the split dimension) sit this out entirely and
    // active ranks neighbour the neighbouring *active* rank.
    const bool has_halo = g_active;
    for (int a = 0; a < 3; ++a) {
        g_halo[a] = (a == g_axis && has_halo) ? 1 : 0;
        g_pad[a] = g_loc[a] + 2 * g_halo[a];
        if (g_pad[a] == 0) g_pad[a] = 2;  // keep allocations non-empty
    }
    g_stride[0] = 1;
    g_stride[1] = g_pad[0];
    g_stride[2] = g_pad[0] * g_pad[1];

    g_prev = (g_active && g_rank > 0 && (size_t)(g_rank - 1) < active_count) ? g_rank - 1 : -1;
    g_next = (g_active && g_rank + 1 < (int)active_count) ? g_rank + 1 : -1;
}

static void initializeGrid(std::vector<Real>& grid) {
    const size_t nx = Gdim[0], ny = Gdim[1];
    for (size_t gz = g_start[2]; gz < g_start[2] + g_loc[2]; ++gz) {
        for (size_t gy = g_start[1]; gy < g_start[1] + g_loc[1]; ++gy) {
            for (size_t gx = g_start[0]; gx < g_start[0] + g_loc[0]; ++gx) {
                const size_t gidx = (gz * ny + gy) * nx + gx;
                grid[local_idx(gx, gy, gz)] = (Real)(gidx % 19) * 1.0;
            }
        }
    }
}

// Compute points whose split-axis global coordinate lies in [lo,hi).
// Points interior in all axes get the 7-point average (same expression /
// summation order as the serial code); all other owned points copy input.
static void computeSplitRange(const Real* __restrict__ in, Real* __restrict__ out,
                              size_t lo, size_t hi) {
    if (lo >= hi || !g_active) return;
    const size_t nx = Gdim[0], ny = Gdim[1], nz = Gdim[2];

    const size_t gz0 = (g_axis == 2) ? lo : g_start[2];
    const size_t gz1 = (g_axis == 2) ? hi : g_start[2] + g_loc[2];
    const size_t gy0 = (g_axis == 1) ? lo : g_start[1];
    const size_t gy1 = (g_axis == 1) ? hi : g_start[1] + g_loc[1];

    // Local x range this rank owns: gx in [g_start[0], g_start[0]+g_loc[0]).
    const size_t xs = g_start[0];
    const size_t xe = xs + g_loc[0];
    const size_t lx0 = g_halo[0];  // local index of first owned x

    // Intersection with global interior x range [1, nx-1), indexed relative
    // to the start of the owned row (row pointer already includes the halo).
    size_t ix0l = 0, ix1l = 0;
    if (nx >= 3 && g_loc[0] > 0) {
        const size_t ig0 = std::max(xs, (size_t)1);
        const size_t ig1 = std::min(xe, nx - 1);
        ix0l = ig0 - xs;
        ix1l = (ig1 > ig0) ? ig1 - xs : ix0l;
        if (ix1l < ix0l) ix1l = ix0l;
    }

    const size_t sy = g_stride[1], sz = g_stride[2];

    for (size_t gz = gz0; gz < gz1; ++gz) {
        const bool gz_int = (gz >= 1 && gz + 1 < nz);
        const size_t lz = (gz - g_start[2] + g_halo[2]) * sz;
        for (size_t gy = gy0; gy < gy1; ++gy) {
            const bool gy_int = (gy >= 1 && gy + 1 < ny);
            const size_t off = lz + (gy - g_start[1] + g_halo[1]) * sy + lx0;
            const Real* __restrict__ src = in + off;
            Real* __restrict__ dst = out + off;

            if (gz_int && gy_int && nx >= 3 && g_loc[0] > 0) {
                // Left boundary segment (at most the global x=0 plane).
                if (ix0l > 0) std::memcpy(dst, src, ix0l * sizeof(Real));
                // Interior segment: identical stencil expression/order.
                for (size_t i = ix0l; i < ix1l; ++i) {
                    dst[i] = (src[i] + src[i - 1] + src[i + 1] + src[i - sy] +
                              src[i + sy] + src[i - sz] + src[i + sz]) / 7.0;
                }
                // Right boundary segment (at most the global x=nx-1 plane).
                const size_t rend = g_loc[0];
                if (ix1l < rend) std::memcpy(dst + ix1l, src + ix1l, (rend - ix1l) * sizeof(Real));
            } else {
                std::memcpy(dst, src, g_loc[0] * sizeof(Real));
            }
        }
    }
}

bool validateResultLocal(const std::vector<Real>& grid) {
    // Owned portion only; combined by caller via MPI reductions.
    for (size_t gz = g_start[2]; gz < g_start[2] + g_loc[2]; ++gz)
        for (size_t gy = g_start[1]; gy < g_start[1] + g_loc[1]; ++gy)
            for (size_t gx = g_start[0]; gx < g_start[0] + g_loc[0]; ++gx) {
                const Real v = grid[local_idx(gx, gy, gz)];
                if (std::isnan(v) || std::isinf(v)) return false;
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

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &g_size);
    const bool root = (g_rank == 0);
    int exitCode = 0;

    size_t nx = 128;
    size_t ny = 0;
    size_t nz = 0;
    int iterations = 10;
    bool validate = false;
    bool printResults = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-x") == 0 && i + 1 < argc) {
            nx = (size_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "-y") == 0 && i + 1 < argc) {
            ny = (size_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "-z") == 0 && i + 1 < argc) {
            nz = (size_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) {
            iterations = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            if (root) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (root) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    if (ny == 0) ny = nx;
    if (nz == 0) nz = nx;

    if (root) {
        printf("3D Stencil Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Iterations: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        fflush(stdout);
    }

    if (nx == 0 || ny == 0 || nz == 0) {
        if (root) printf("Validation failed: grid dimensions must be positive\n");
        MPI_Finalize();
        return 1;
    }

    setupDecomposition(nx, ny, nz);

    const size_t localSize = g_pad[0] * g_pad[1] * g_pad[2];
    const size_t planeSize = g_stride[2];  // elements per z-layer (z-split: nx*ny)
    std::vector<Real> buf[2];
    buf[0].assign(localSize, 0.0);
    buf[1].assign(localSize, 0.0);

    if (root) printf("Initializing grid...\n");
    initializeGrid(buf[0]);

    // Face sizes / packing buffers (only needed for x/y splits).
    const size_t faceSize = (g_axis == 2) ? planeSize
                              : (g_axis == 1) ? g_loc[0] * g_loc[2]
                                              : g_loc[1] * g_loc[2];
    std::vector<Real> sendBuf[2], recvBuf[2];
    if (g_axis != 2) {
        sendBuf[0].assign(faceSize, 0.0); sendBuf[1].assign(faceSize, 0.0);
        recvBuf[0].assign(faceSize, 0.0); recvBuf[1].assign(faceSize, 0.0);
    }

    const size_t s0 = g_start[g_axis];
    const size_t sEnd = s0 + g_loc[g_axis];
    const size_t dimA = Gdim[g_axis];
    const bool firstNeedsHalo = g_active && g_prev >= 0 && s0 >= 1 && s0 + 1 < dimA;
    const bool lastNeedsHalo  = g_active && g_next >= 0 && (sEnd - 1) >= 1 && (sEnd - 1) + 1 < dimA;
    const size_t safeLo = s0 + (firstNeedsHalo ? 1 : 0);
    const size_t safeHi = sEnd - (lastNeedsHalo ? 1 : 0);

    if (root) printf("Running stencil computation...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    int cur = 0;
    MPI_Request reqs[4];
    for (int iter = 0; iter < iterations; ++iter) {
        Real* srcPtr = buf[cur].data();
        Real* dstPtr = buf[1 - cur].data();
        int nreq = 0;

        if (g_active && (g_prev >= 0 || g_next >= 0)) {
            // --- post receives for halo layers ---
            if (g_axis == 2) {
                if (g_prev >= 0)
                    MPI_Irecv(srcPtr, (int)planeSize, MPI_DOUBLE, g_prev, 1, MPI_COMM_WORLD, &reqs[nreq++]);
                if (g_next >= 0)
                    MPI_Irecv(srcPtr + (g_loc[2] + 1) * planeSize, (int)planeSize, MPI_DOUBLE, g_next, 2, MPI_COMM_WORLD, &reqs[nreq++]);
            } else {
                if (g_prev >= 0)
                    MPI_Irecv(recvBuf[0].data(), (int)faceSize, MPI_DOUBLE, g_prev, 1, MPI_COMM_WORLD, &reqs[nreq++]);
                if (g_next >= 0)
                    MPI_Irecv(recvBuf[1].data(), (int)faceSize, MPI_DOUBLE, g_next, 2, MPI_COMM_WORLD, &reqs[nreq++]);
            }

            // --- pack faces (x/y splits) and post sends ---
            if (g_axis == 1) {
                const size_t lyF = 1, lyL = g_loc[1];  // local y of first/last owned
                if (g_prev >= 0) {
                    for (size_t lz = 0; lz < g_loc[2]; ++lz)
                        std::memcpy(&sendBuf[0][lz * g_loc[0]],
                                    srcPtr + (lz + g_halo[2]) * g_stride[2] + lyF * g_stride[1] + g_halo[0],
                                    g_loc[0] * sizeof(Real));
                    MPI_Isend(sendBuf[0].data(), (int)faceSize, MPI_DOUBLE, g_prev, 2, MPI_COMM_WORLD, &reqs[nreq++]);
                }
                if (g_next >= 0) {
                    for (size_t lz = 0; lz < g_loc[2]; ++lz)
                        std::memcpy(&sendBuf[1][lz * g_loc[0]],
                                    srcPtr + (lz + g_halo[2]) * g_stride[2] + lyL * g_stride[1] + g_halo[0],
                                    g_loc[0] * sizeof(Real));
                    MPI_Isend(sendBuf[1].data(), (int)faceSize, MPI_DOUBLE, g_next, 1, MPI_COMM_WORLD, &reqs[nreq++]);
                }
            } else if (g_axis == 0) {
                const size_t lxF = 1, lxL = g_loc[0];
                if (g_prev >= 0) {
                    size_t k = 0;
                    for (size_t gz = g_start[2]; gz < g_start[2] + g_loc[2]; ++gz)
                        for (size_t gy = g_start[1]; gy < g_start[1] + g_loc[1]; ++gy)
                            sendBuf[0][k++] = srcPtr[local_idx(g_start[0] + lxF - 1, gy, gz)];
                    MPI_Isend(sendBuf[0].data(), (int)faceSize, MPI_DOUBLE, g_prev, 2, MPI_COMM_WORLD, &reqs[nreq++]);
                }
                if (g_next >= 0) {
                    size_t k = 0;
                    for (size_t gz = g_start[2]; gz < g_start[2] + g_loc[2]; ++gz)
                        for (size_t gy = g_start[1]; gy < g_start[1] + g_loc[1]; ++gy)
                            sendBuf[1][k++] = srcPtr[local_idx(g_start[0] + lxL - 1, gy, gz)];
                    MPI_Isend(sendBuf[1].data(), (int)faceSize, MPI_DOUBLE, g_next, 1, MPI_COMM_WORLD, &reqs[nreq++]);
                }
            } else {  // z-split: contiguous planes, zero-copy
                if (g_prev >= 0)
                    MPI_Isend(srcPtr + planeSize, (int)planeSize, MPI_DOUBLE, g_prev, 2, MPI_COMM_WORLD, &reqs[nreq++]);
                if (g_next >= 0)
                    MPI_Isend(srcPtr + g_loc[2] * planeSize, (int)planeSize, MPI_DOUBLE, g_next, 1, MPI_COMM_WORLD, &reqs[nreq++]);
            }

            // --- compute layers that do not depend on halos while in flight ---
            computeSplitRange(srcPtr, dstPtr, safeLo, safeHi);

            MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);

            // --- unpack received faces into halo slots ---
            if (g_axis == 1) {
                if (g_prev >= 0)
                    for (size_t lz = 0; lz < g_loc[2]; ++lz)
                        std::memcpy(srcPtr + (lz + g_halo[2]) * g_stride[2] + 0 * g_stride[1] + g_halo[0],
                                    &recvBuf[0][lz * g_loc[0]], g_loc[0] * sizeof(Real));
                if (g_next >= 0)
                    for (size_t lz = 0; lz < g_loc[2]; ++lz)
                        std::memcpy(srcPtr + (lz + g_halo[2]) * g_stride[2] + (g_loc[1] + 1) * g_stride[1] + g_halo[0],
                                    &recvBuf[1][lz * g_loc[0]], g_loc[0] * sizeof(Real));
            } else if (g_axis == 0) {
                if (g_prev >= 0) {
                    size_t k = 0;
                    for (size_t gz = g_start[2]; gz < g_start[2] + g_loc[2]; ++gz)
                        for (size_t gy = g_start[1]; gy < g_start[1] + g_loc[1]; ++gy)
                            srcPtr[local_idx(g_start[0] - 1, gy, gz)] = recvBuf[0][k++];
                }
                if (g_next >= 0) {
                    size_t k = 0;
                    for (size_t gz = g_start[2]; gz < g_start[2] + g_loc[2]; ++gz)
                        for (size_t gy = g_start[1]; gy < g_start[1] + g_loc[1]; ++gy)
                            srcPtr[local_idx(g_start[0] + g_loc[0], gy, gz)] = recvBuf[1][k++];
                }
            }

            // --- remaining (halo-dependent boundary) layers ---
            computeSplitRange(srcPtr, dstPtr, s0, safeLo);
            computeSplitRange(srcPtr, dstPtr, safeHi, sEnd);
        } else {
            computeSplitRange(srcPtr, dstPtr, s0, sEnd);
        }
        cur = 1 - cur;
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    // Use a finer-grained duration for the reported throughput.
    double secs = std::chrono::duration<double>(end - start).count();
    MPI_Allreduce(MPI_IN_PLACE, &secs, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    duration = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::duration<double>(secs));

    if (root) {
        printf("Computation time: %ld ms\n", (long)duration.count());
        double cellUpdates = (nx >= 2 && ny >= 2 && nz >= 2)
            ? (double)((nx - 2) * (ny - 2) * (nz - 2)) * (double)std::max(iterations, 0)
            : 0.0;
        double mcups = (secs > 0.0) ? cellUpdates / secs / 1e6 : 0.0;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
        fflush(stdout);
    }

    const std::vector<Real>& finalGrid = buf[cur];

    if (printResults) {
        MPI_Barrier(MPI_COMM_WORLD);
        std::vector<Real> full;
        if (root) full.assign(nx * ny * nz, 0.0);

        // Gather owned slab(s) into the full grid on rank 0, in global order.
        std::vector<int> counts((size_t)g_size), displs((size_t)g_size);
        if (g_axis == 2) {
            for (int r = 0; r < g_size; ++r) {
                // recompute rank r's slab extent
                const size_t base = nz / (size_t)g_size, rem = nz % (size_t)g_size;
                const size_t lr = base + ((size_t)r < rem ? 1 : 0);
                const size_t sr = (size_t)r * base + std::min<size_t>((size_t)r, rem);
                counts[(size_t)r] = (int)(lr * nx * ny);
                displs[(size_t)r] = (int)(sr * nx * ny);
            }
            MPI_Gatherv(finalGrid.data() + planeSize, (int)(g_loc[2] * nx * ny), MPI_DOUBLE,
                        root ? full.data() : nullptr, root ? counts.data() : nullptr,
                        root ? displs.data() : nullptr, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        } else if (g_axis == 1) {
            const size_t base = ny / (size_t)g_size, rem = ny % (size_t)g_size;
            for (int r = 0; r < g_size; ++r) {
                const size_t lr = base + ((size_t)r < rem ? 1 : 0);
                const size_t sr = (size_t)r * base + std::min<size_t>((size_t)r, rem);
                counts[(size_t)r] = (int)(lr * nx);
                displs[(size_t)r] = (int)(sr * nx);
            }
            for (size_t gz = 0; gz < nz; ++gz) {
                const Real* sptr = finalGrid.data() + gz * g_stride[2] + g_halo[1] * g_stride[1] + g_halo[0];
                MPI_Gatherv(sptr, (int)(g_loc[1] * nx), MPI_DOUBLE,
                            root ? full.data() + gz * nx * ny : nullptr,
                            root ? counts.data() : nullptr,
                            root ? displs.data() : nullptr, MPI_DOUBLE, 0, MPI_COMM_WORLD);
            }
        } else {
            const size_t base = nx / (size_t)g_size, rem = nx % (size_t)g_size;
            for (int r = 0; r < g_size; ++r) {
                const size_t lr = base + ((size_t)r < rem ? 1 : 0);
                const size_t sr = (size_t)r * base + std::min<size_t>((size_t)r, rem);
                counts[(size_t)r] = (int)lr;
                displs[(size_t)r] = (int)sr;
            }
            for (size_t gz = 0; gz < nz; ++gz)
                for (size_t gy = 0; gy < ny; ++gy) {
                    const Real* sptr = finalGrid.data() + local_idx(g_start[0], gy, gz);
                    MPI_Gatherv(sptr, (int)g_loc[0], MPI_DOUBLE,
                                root ? full.data() + gz * nx * ny + gy * nx : nullptr,
                                root ? counts.data() : nullptr,
                                root ? displs.data() : nullptr, MPI_DOUBLE, 0, MPI_COMM_WORLD);
                }
        }
        if (root) print_results(full, "Grid");
    }

    if (validate) {
        if (root) printf("Validating result...\n");
        int localBad = validateResultLocal(finalGrid) ? 0 : 1;
        int anyBad = 0;
        MPI_Allreduce(&localBad, &anyBad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

        Real lmin = 0.0, lmax = 0.0;
        bool haveLocal = g_active && g_loc[0] > 0 && g_loc[1] > 0 && g_loc[2] > 0;
        if (haveLocal) {
            lmin = lmax = finalGrid[local_idx(g_start[0], g_start[1], g_start[2])];
            for (size_t gz = g_start[2]; gz < g_start[2] + g_loc[2]; ++gz)
                for (size_t gy = g_start[1]; gy < g_start[1] + g_loc[1]; ++gy) {
                    const Real* row = &finalGrid[local_idx(g_start[0], gy, gz)];
                    for (size_t i = 0; i < g_loc[0]; ++i) {
                        lmin = std::min(lmin, row[i]);
                        lmax = std::max(lmax, row[i]);
                    }
                }
        } else {
            lmin = 1e300; lmax = -1e300;
        }
        Real gmin = 0.0, gmax = 0.0;
        MPI_Allreduce(&lmin, &gmin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&lmax, &gmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

        if (root) {
            if (anyBad) {
                printf("Validation failed: found NaN or Inf value\n");
            } else {
                printf("Value range: [%.6f, %.6f]\n", gmin, gmax);
                if (gmax > 1e6 || gmin < -1e6) {
                    printf("Validation failed: values out of expected range\n");
                    anyBad = 1;
                }
            }
            // Broadcast verdict so every rank exits consistently.
        }
        MPI_Bcast(&anyBad, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (anyBad == 0) {
            if (root) printf("Validation: PASSED\n");
            exitCode = 0;
        } else {
            if (root) printf("Validation: FAILED\n");
            exitCode = 1;
        }
    }

    MPI_Finalize();
    return exitCode;
}
