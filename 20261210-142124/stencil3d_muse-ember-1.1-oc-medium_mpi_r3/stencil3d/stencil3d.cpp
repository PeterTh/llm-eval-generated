#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

using Real = double;

// MPI-parallel 7-point 3D stencil.
//
// Decomposition: 1D slab decomposition along Z.  Planes perpendicular to Z
// are contiguous in memory (idx = z*(nx*ny) + y*nx + x), so each rank owns a
// contiguous range of whole z-planes and the two halo regions it needs are
// single contiguous blocks of nx*ny doubles.  Halo exchange is therefore
// zero-copy: MPI reads/writes the halo planes directly in the padded local
// buffers via non-blocking send/receive.  Interior planes that do not depend
// on halo data are computed while communication is in flight; the two
// slab-edge planes are computed after MPI_Waitall.
//
// Each rank stores its slab with one halo plane on each side:
//   plane 0             : halo below (z = z_start-1)
//   planes 1..nz_local  : owned real planes
//   plane nz_local+1    : halo above (z = z_start+nz_local)
// Semantics are preserved exactly: a point is updated iff it is a global
// interior point (1..n-2 in every dimension), using the same summation order
// (center+left+right+front+back+bottom+top)/7.0 as the serial code; all
// global boundary points are copied unchanged.

namespace {

// Compute one owned plane `rz` (0-based among owned planes) from src to dst.
// src/dst are padded buffers; owned plane rz lives at offset (rz+1)*plane.
inline void computePlane(const Real* __restrict__ src, Real* __restrict__ dst,
                         size_t rz, size_t gz, size_t nx, size_t ny, size_t nz,
                         size_t plane) {
    const size_t srcOff = (rz + 1) * plane;
    const Real* sPlane = src + srcOff;
    Real* dPlane = dst + srcOff;

    if (gz == 0 || gz == nz - 1) {
        // Global boundary plane: copy unchanged.
        std::memcpy(dPlane, sPlane, plane * sizeof(Real));
        return;
    }

    const Real* sBottom = sPlane - plane;
    const Real* sTop = sPlane + plane;

    for (size_t y = 0; y < ny; ++y) {
        const size_t rowOff = y * nx;
        Real* dRow = dPlane + rowOff;
        if (y == 0 || y == ny - 1) {
            std::memcpy(dRow, sPlane + rowOff, nx * sizeof(Real));
            continue;
        }
        // Global x boundaries are copied unchanged.
        dRow[0] = sPlane[rowOff];
        if (nx > 1) dRow[nx - 1] = sPlane[rowOff + nx - 1];

        const Real* sRow = sPlane + rowOff;
        const Real* sFront = sBottom + rowOff;
        const Real* sBack = sTop + rowOff;
        const Real* sRowF = sPlane + rowOff - nx;
        const Real* sRowB = sPlane + rowOff + nx;
        // Same operand order as the serial code for bit-identical results.
        for (size_t x = 1; x + 1 < nx; ++x) {
            const Real center = sRow[x];
            const Real left = sRow[x - 1];
            const Real right = sRow[x + 1];
            const Real front = sRowF[x];
            const Real back = sRowB[x];
            const Real bottom = sFront[x];
            const Real top = sBack[x];
            dRow[x] = (center + left + right + front + back + bottom + top) / 7.0;
        }
    }
}

bool validateResult(const std::vector<Real>& grid) {
    // Simple sanity checks (identical to the serial version).
    for (const auto& val : grid) {
        if (std::isnan(val) || std::isinf(val)) {
            printf("Validation failed: found NaN or Inf value\n");
            return false;
        }
    }
    if (grid.empty()) return true;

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

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const bool isRoot = (rank == 0);

    size_t nx = 128;
    size_t ny = 0;  // Will be set to nx if not specified
    size_t nz = 0;  // Will be set to nx if not specified
    int iterations = 10;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments (identical on every rank).
    bool help = false;
    const char* badOption = nullptr;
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
            help = true;
        } else {
            badOption = argv[i];
            break;
        }
    }

    if (help) {
        if (isRoot) printUsage(argv[0]);
        MPI_Finalize();
        return 0;
    }
    if (badOption) {
        if (isRoot) {
            printf("Unknown option: %s\n", badOption);
            printUsage(argv[0]);
        }
        MPI_Finalize();
        return 1;
    }

    if (ny == 0) ny = nx;
    if (nz == 0) nz = nx;

    if (isRoot) {
        printf("3D Stencil Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Iterations: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        fflush(stdout);
    }

    const size_t gridSize = nx * ny * nz;
    const size_t plane = nx * ny;  // elements per z-plane

    // --- 1D slab decomposition along Z (balanced, larger slabs first) ---
    const size_t base = (size > 0) ? nz / static_cast<size_t>(size) : nz;
    const size_t rem = (size > 0) ? nz % static_cast<size_t>(size) : 0;
    const size_t r = static_cast<size_t>(rank);
    const size_t nzLocal = base + (r < rem ? 1 : 0);
    const size_t zStart = r * base + std::min(r, rem);
    const bool hasPrev = (zStart > 0);
    const bool hasNext = (zStart + nzLocal < nz);
    const bool active = (nzLocal > 0 && plane > 0);

    // Padded local buffers: halo plane + owned planes + halo plane.
    const size_t paddedSize = (nzLocal + 2) * plane;
    std::vector<Real> grid1(paddedSize);
    std::vector<Real> grid2(paddedSize);

    // Initialize owned planes with the serial formula on global indices:
    // value = ((z_global*nx*ny + y*nx + x) % 19) * 1.0.
    if (active) {
        Real* g = grid1.data() + plane;  // first owned plane
        for (size_t lz = 0; lz < nzLocal; ++lz) {
            const size_t gz = zStart + lz;
            const size_t baseIdx = gz * plane;
            Real* planePtr = g + lz * plane;
            for (size_t y = 0; y < ny; ++y) {
                const size_t rowBase = baseIdx + y * nx;
                Real* row = planePtr + y * nx;
                for (size_t x = 0; x < nx; ++x) {
                    row[x] = static_cast<Real>((rowBase + x) % 19) * 1.0;
                }
            }
        }
    }

    if (isRoot) {
        printf("Initializing grid...\n");
        printf("Running stencil computation...\n");
        fflush(stdout);
    }

    // Tags: r -> r+1 uses 101, r+1 -> r uses 202 (matching on both sides).
    constexpr int kTagToNext = 101;
    constexpr int kTagToPrev = 202;
    const int planeCount = static_cast<int>(plane);

    MPI_Barrier(MPI_COMM_WORLD);
    const double tStart = MPI_Wtime();

    for (int iter = 0; iter < iterations; ++iter) {
        std::vector<Real>& srcVec = (iter % 2 == 0) ? grid1 : grid2;
        std::vector<Real>& dstVec = (iter % 2 == 0) ? grid2 : grid1;
        Real* src = srcVec.data();
        Real* dst = dstVec.data();

        MPI_Request reqs[4];
        int nReq = 0;

        if (active) {
            // Post receives into halo planes first, then sends of the
            // edge owned planes (all zero-copy, contiguous).
            if (hasPrev) {
                MPI_Irecv(src, planeCount, MPI_DOUBLE, rank - 1, kTagToNext,
                          MPI_COMM_WORLD, &reqs[nReq++]);
            }
            if (hasNext) {
                MPI_Irecv(src + (nzLocal + 1) * plane, planeCount, MPI_DOUBLE,
                          rank + 1, kTagToPrev, MPI_COMM_WORLD, &reqs[nReq++]);
            }
            if (hasPrev) {
                MPI_Isend(src + plane, planeCount, MPI_DOUBLE, rank - 1,
                          kTagToPrev, MPI_COMM_WORLD, &reqs[nReq++]);
            }
            if (hasNext) {
                MPI_Isend(src + nzLocal * plane, planeCount, MPI_DOUBLE,
                          rank + 1, kTagToNext, MPI_COMM_WORLD, &reqs[nReq++]);
            }

            // Overlap: compute interior owned planes (away from slab edges),
            // which only need data already present locally.
            for (size_t lz = 1; lz + 1 < nzLocal; ++lz) {
                computePlane(src, dst, lz, zStart + lz, nx, ny, nz, plane);
            }

            if (nReq > 0) MPI_Waitall(nReq, reqs, MPI_STATUSES_IGNORE);

            // Slab-edge planes need the freshly received halo data.
            computePlane(src, dst, 0, zStart, nx, ny, nz, plane);
            if (nzLocal > 1) {
                computePlane(src, dst, nzLocal - 1, zStart + nzLocal - 1, nx,
                             ny, nz, plane);
            }
        }
        // Inactive (empty-slab) ranks still execute the same loop skeleton;
        // they own no planes and need no communication (trailing ranks only,
        // since slabs are dealt out in order).  No collective is used inside
        // the loop, so active ranks never block on them.
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const double tEnd = MPI_Wtime();
    const double localElapsed = tEnd - tStart;
    double elapsed = 0.0;
    MPI_Reduce(&localElapsed, &elapsed, 1, MPI_DOUBLE, MPI_MAX, 0,
               MPI_COMM_WORLD);

    if (isRoot) {
        const long ms = static_cast<long>(elapsed * 1000.0);
        printf("Computation time: %ld ms\n", ms);
        const double cellUpdates =
            (nx >= 2 && ny >= 2 && nz >= 2)
                ? static_cast<double>((nx - 2) * (ny - 2) * (nz - 2)) * iterations
                : 0.0;
        const double mcups = (elapsed > 0.0) ? cellUpdates / elapsed / 1e6 : 0.0;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
        fflush(stdout);
    }

    // Final buffer after `iterations` swaps: even -> grid1, odd -> grid2.
    std::vector<Real>& finalVec = (iterations % 2 == 0) ? grid1 : grid2;

    int exitCode = 0;

    if (printResults || validate) {
        // Gather owned planes (contiguous per rank) into the full grid on
        // rank 0, in global z order, so results/validation are identical
        // to the serial program for any rank count.
        std::vector<Real> fullGrid;
        Real* recvBuf = nullptr;
        std::vector<int> recvCounts(static_cast<size_t>(size));
        std::vector<int> displs(static_cast<size_t>(size));
        size_t offset = 0;
        for (int p = 0; p < size; ++p) {
            const size_t pp = static_cast<size_t>(p);
            const size_t cnt =
                (base + (pp < rem ? 1 : 0)) * plane;
            recvCounts[pp] = static_cast<int>(cnt);
            displs[pp] = static_cast<int>(offset);
            offset += cnt;
        }
        if (isRoot) {
            fullGrid.assign(gridSize, 0.0);
            recvBuf = fullGrid.data();
        }
        const Real* sendBuf = active ? (finalVec.data() + plane) : finalVec.data();
        const int sendCount = static_cast<int>(nzLocal * plane);
        MPI_Gatherv(sendBuf, sendCount, MPI_DOUBLE, recvBuf, recvCounts.data(),
                    displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

        if (isRoot) {
            if (printResults) {
                print_results(fullGrid, "Grid");
            }
            if (validate) {
                printf("Validating result...\n");
                const bool valid = validateResult(fullGrid);
                printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
                exitCode = valid ? 0 : 1;
            }
            fflush(stdout);
        }
        MPI_Bcast(&exitCode, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }

    MPI_Finalize();
    return exitCode;
}
