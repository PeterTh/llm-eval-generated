#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

// MPI-parallel Cahn-Hilliard.
//
// Domain decomposition: balanced 3D Cartesian partition (chosen to
// minimise face area / communication volume for the given grid and
// process count).  Each rank owns a brick plus a 1-cell ghost layer
// on every side (padded arrays).  The 7-point Laplacians only need
// axial face neighbours, so only faces are exchanged -- no corners.
//
// Per time step (two Laplacian stages):
//   1. post non-blocking halo exchange of c
//   2. compute mu for the interior (independent of halos)
//   3. wait, unpack halos (+ clamped physical BCs), compute mu shell
//   4. post halo exchange of mu, compute cnew interior, wait, shell
// This overlaps communication with interior work and keeps the
// arithmetic (order and expressions) identical to the serial code,
// giving bit-identical results.

namespace {

struct Local {
    size_t lx = 0, ly = 0, lz = 0;      // interior extents
    size_t gx = 0, gy = 0, gz = 0;      // global starts
    size_t LX = 0, LY = 0, LZ = 0;      // padded extents (+2)
    size_t SY = 0, SZ = 0;              // padded strides
};

// Balanced block partition: length and start of chunk `coord' of `p'.
inline void partition(size_t n, int p, int coord, size_t& len, size_t& start) {
    const size_t base = n / static_cast<size_t>(p);
    const size_t rem = n % static_cast<size_t>(p);
    const size_t c = static_cast<size_t>(coord);
    len = base + (c < rem ? 1 : 0);
    start = c * base + std::min(c, rem);
}

// Choose (px,py,pz) with product == size minimising the per-rank
// communication surface 2*(ly*lz + lx*lz + lx*ly) (terms dropped when
// the corresponding dimension is not split), preferring balanced
// bricks on ties.  Restrictions px<=nx etc. keep every brick non-empty
// whenever a feasible factorisation exists.
bool chooseDims(int size, size_t nx, size_t ny, size_t nz, int dims[3]) {
    dims[0] = dims[1] = dims[2] = 1;
    if (size <= 1) return true;
    auto ceilDiv = [](size_t a, size_t b) { return (a + b - 1) / b; };
    double bestScore = std::numeric_limits<double>::max();
    double bestImb = std::numeric_limits<double>::max();
    int bd[3] = {size, 1, 1};
    bool found = false;
    for (int px = 1; px <= size; ++px) {
        if (size % px != 0) continue;
        for (int py = 1; py <= size / px; ++py) {
            const int pz = size / (px * py);
            if (px * py * pz != size) continue;
            if (static_cast<size_t>(px) > nx || static_cast<size_t>(py) > ny ||
                static_cast<size_t>(pz) > nz)
                continue;
            const size_t lx = ceilDiv(nx, static_cast<size_t>(px));
            const size_t ly = ceilDiv(ny, static_cast<size_t>(py));
            const size_t lz = ceilDiv(nz, static_cast<size_t>(pz));
            double comm = 0.0;
            if (px > 1) comm += 2.0 * static_cast<double>(ly * lz);
            if (py > 1) comm += 2.0 * static_cast<double>(lx * lz);
            if (pz > 1) comm += 2.0 * static_cast<double>(lx * ly);
            // Load imbalance proxy: largest brick relative to mean.
            const double imb = static_cast<double>(lx * ly * lz) /
                               (static_cast<double>(nx * ny * nz) / size);
            double score = comm;
            // Tiny tie-breaker favouring balance without outweighing comm.
            const double combined = score + 1e-9 * imb;
            const double bestComb = bestScore + 1e-9 * bestImb;
            if (!found || combined < bestComb) {
                found = true;
                bestScore = score;
                bestImb = imb;
                bd[0] = px; bd[1] = py; bd[2] = pz;
            }
        }
    }
    if (!found) return false;  // e.g. prime size larger than every dimension
    dims[0] = bd[0]; dims[1] = bd[1]; dims[2] = bd[2];
    return true;
}

// Chemical potential over a local range [z0,z1) x [y0,y1) x [x0,x1)
// of interior-local coordinates.  Arithmetic identical to serial code.
inline void computeMuRange(const double* __restrict__ c, double* __restrict__ mu,
                           const Local& L, const double dx, const double dy, const double dz,
                           const double gamma, const double e_AA, const double e_BB,
                           const double e_AB,
                           size_t z0, size_t z1, size_t y0, size_t y1, size_t x0, size_t x1) {
    const double idx2 = dx * dx, idy2 = dy * dy, idz2 = dz * dz;
    for (size_t z = z0; z < z1; ++z) {
        for (size_t y = y0; y < y1; ++y) {
            const size_t base = (z + 1) * L.SZ + (y + 1) * L.SY + 1;
            const double* __restrict__ crow = c + base;
            double* __restrict__ mrow = mu + base;
            for (size_t x = x0; x < x1; ++x) {
                const double cv = crow[x];
                const double cxx = (crow[x + 1] + crow[x - 1] - 2.0 * cv) / idx2;
                const double cyy = (crow[x + static_cast<ptrdiff_t>(L.SY)] +
                                    crow[x - static_cast<ptrdiff_t>(L.SY)] - 2.0 * cv) / idy2;
                const double czz = (crow[x + static_cast<ptrdiff_t>(L.SZ)] +
                                    crow[x - static_cast<ptrdiff_t>(L.SZ)] - 2.0 * cv) / idz2;
                const double lap = cxx + cyy + czz;
                mrow[x] = 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB)
                          + 3.0 * cv + cv * cv * cv - gamma * lap;
            }
        }
    }
}

// Concentration update over a local range.  Arithmetic identical to serial.
inline void computeUpdateRange(const double* __restrict__ cold, double* __restrict__ cnew,
                               const double* __restrict__ mu,
                               const Local& L, const double D, const double dt,
                               const double dx, const double dy, const double dz,
                               size_t z0, size_t z1, size_t y0, size_t y1, size_t x0, size_t x1) {
    const double idx2 = dx * dx, idy2 = dy * dy, idz2 = dz * dz;
    const double dtD = dt * D;
    for (size_t z = z0; z < z1; ++z) {
        for (size_t y = y0; y < y1; ++y) {
            const size_t base = (z + 1) * L.SZ + (y + 1) * L.SY + 1;
            const double* __restrict__ murow = mu + base;
            const double* __restrict__ crow = cold + base;
            double* __restrict__ nrow = cnew + base;
            for (size_t x = x0; x < x1; ++x) {
                const double mv = murow[x];
                const double cxx = (murow[x + 1] + murow[x - 1] - 2.0 * mv) / idx2;
                const double cyy = (murow[x + static_cast<ptrdiff_t>(L.SY)] +
                                    murow[x - static_cast<ptrdiff_t>(L.SY)] - 2.0 * mv) / idy2;
                const double czz = (murow[x + static_cast<ptrdiff_t>(L.SZ)] +
                                    murow[x - static_cast<ptrdiff_t>(L.SZ)] - 2.0 * mv) / idz2;
                const double lap = cxx + cyy + czz;
                nrow[x] = crow[x] + dtD * lap;
            }
        }
    }
}

// Compute the 1-cell shell (all interior cells not in the inner box)
// as a disjoint union of slabs, avoiding per-cell branch tests.
template <typename F>
inline void forShell(const Local& L, F&& rangeFn) {
    if (L.lz == 0 || L.ly == 0 || L.lx == 0) return;
    auto midRange = [](size_t n, size_t& a, size_t& b) {
        a = std::min<size_t>(1, n);
        b = (n > 1) ? n - 1 : a;
    };
    size_t zm0, zm1, ym0, ym1;
    midRange(L.lz, zm0, zm1);
    midRange(L.ly, ym0, ym1);
    // z slabs (full xy)
    rangeFn(0, 1, 0, L.ly, 0, L.lx);
    if (L.lz > 1) rangeFn(L.lz - 1, L.lz, 0, L.ly, 0, L.lx);
    // y slabs (middle z, full x)
    if (zm0 < zm1) {
        rangeFn(zm0, zm1, 0, 1, 0, L.lx);
        if (L.ly > 1) rangeFn(zm0, zm1, L.ly - 1, L.ly, 0, L.lx);
    }
    // x slabs (middle z, middle y)
    if (zm0 < zm1 && ym0 < ym1) {
        rangeFn(zm0, zm1, ym0, ym1, 0, 1);
        if (L.lx > 1) rangeFn(zm0, zm1, ym0, ym1, L.lx - 1, L.lx);
    }
}

struct Halo {
    MPI_Comm cart = MPI_COMM_NULL;
    int nbr[6] = {MPI_PROC_NULL, MPI_PROC_NULL, MPI_PROC_NULL,
                  MPI_PROC_NULL, MPI_PROC_NULL, MPI_PROC_NULL};  // -x,+x,-y,+y,-z,+z
    Local L;
    size_t nx = 0, ny = 0, nz = 0;
    size_t cnt[6] = {0, 0, 0, 0, 0, 0};
    std::vector<double> sendBuf[6], recvBuf[6];
    MPI_Request req[12];
    int nreq = 0;

    void init(MPI_Comm cart_, const int nbr_[6], const Local& L_, size_t nx_, size_t ny_, size_t nz_) {
        cart = cart_; L = L_; nx = nx_; ny = ny_; nz = nz_;
        for (int d = 0; d < 6; ++d) nbr[d] = nbr_[d];
        cnt[0] = cnt[1] = L.ly * L.lz;
        cnt[2] = cnt[3] = L.lx * L.lz;
        cnt[4] = cnt[5] = L.lx * L.ly;
        for (int d = 0; d < 6; ++d) {
            sendBuf[d].assign(cnt[d], 0.0);
            recvBuf[d].assign(cnt[d], 0.0);
        }
    }

    inline size_t pidx(size_t x, size_t y, size_t z) const {
        return (z + 1) * L.SZ + (y + 1) * L.SY + (x + 1);
    }

    void packDir(const double* data, int d) {
        double* __restrict__ buf = sendBuf[d].data();
        size_t k = 0;
        switch (d) {
            case 0:  // -x face: x=0
                for (size_t z = 0; z < L.lz; ++z)
                    for (size_t y = 0; y < L.ly; ++y) buf[k++] = data[pidx(0, y, z)];
                break;
            case 1:  // +x face: x=lx-1
                for (size_t z = 0; z < L.lz; ++z)
                    for (size_t y = 0; y < L.ly; ++y) buf[k++] = data[pidx(L.lx - 1, y, z)];
                break;
            case 2:  // -y face: y=0
                for (size_t z = 0; z < L.lz; ++z)
                    for (size_t x = 0; x < L.lx; ++x) buf[k++] = data[pidx(x, 0, z)];
                break;
            case 3:  // +y face: y=ly-1
                for (size_t z = 0; z < L.lz; ++z)
                    for (size_t x = 0; x < L.lx; ++x) buf[k++] = data[pidx(x, L.ly - 1, z)];
                break;
            case 4:  // -z face: z=0
                for (size_t y = 0; y < L.ly; ++y)
                    for (size_t x = 0; x < L.lx; ++x) buf[k++] = data[pidx(x, y, 0)];
                break;
            default:  // +z face: z=lz-1
                for (size_t y = 0; y < L.ly; ++y)
                    for (size_t x = 0; x < L.lx; ++x) buf[k++] = data[pidx(x, y, L.lz - 1)];
                break;
        }
    }

    void unpackDir(double* data, int d) {
        const double* __restrict__ buf = recvBuf[d].data();
        size_t k = 0;
        switch (d) {
            case 0:  // ghost x=-1 (padded x=0)
                for (size_t z = 0; z < L.lz; ++z)
                    for (size_t y = 0; y < L.ly; ++y)
                        data[(z + 1) * L.SZ + (y + 1) * L.SY + 0] = buf[k++];
                break;
            case 1:  // ghost x=lx (padded x=lx+1)
                for (size_t z = 0; z < L.lz; ++z)
                    for (size_t y = 0; y < L.ly; ++y)
                        data[(z + 1) * L.SZ + (y + 1) * L.SY + (L.lx + 1)] = buf[k++];
                break;
            case 2:  // ghost y=-1
                for (size_t z = 0; z < L.lz; ++z)
                    for (size_t x = 0; x < L.lx; ++x)
                        data[(z + 1) * L.SZ + 0 * L.SY + (x + 1)] = buf[k++];
                break;
            case 3:  // ghost y=ly
                for (size_t z = 0; z < L.lz; ++z)
                    for (size_t x = 0; x < L.lx; ++x)
                        data[(z + 1) * L.SZ + (L.ly + 1) * L.SY + (x + 1)] = buf[k++];
                break;
            case 4:  // ghost z=-1
                for (size_t y = 0; y < L.ly; ++y)
                    for (size_t x = 0; x < L.lx; ++x)
                        data[0 * L.SZ + (y + 1) * L.SY + (x + 1)] = buf[k++];
                break;
            default:  // ghost z=lz
                for (size_t y = 0; y < L.ly; ++y)
                    for (size_t x = 0; x < L.lx; ++x)
                        data[(L.lz + 1) * L.SZ + (y + 1) * L.SY + (x + 1)] = buf[k++];
                break;
        }
    }

    // Clamped (replicate-edge) physical boundary for sides with no neighbour.
    void fillPhysical(double* data) {
        if (L.lx == 0 || L.ly == 0 || L.lz == 0) return;
        if (L.gx == 0) {  // -x ghost = x=0 plane
            for (size_t z = 0; z < L.lz; ++z)
                for (size_t y = 0; y < L.ly; ++y)
                    data[pidx(L.lx, y, z) - (L.lx + 1)] = data[pidx(0, y, z)];
        }
        if (L.gx + L.lx == nx) {  // +x ghost = x=lx-1 plane
            for (size_t z = 0; z < L.lz; ++z)
                for (size_t y = 0; y < L.ly; ++y)
                    data[pidx(L.lx, y, z)] = data[pidx(L.lx - 1, y, z)];
        }
        if (L.gy == 0) {
            for (size_t z = 0; z < L.lz; ++z)
                for (size_t x = 0; x < L.lx; ++x)
                    data[pidx(x, L.ly, z) - (L.ly + 1) * L.SY] = data[pidx(x, 0, z)];
        }
        if (L.gy + L.ly == ny) {
            for (size_t z = 0; z < L.lz; ++z)
                for (size_t x = 0; x < L.lx; ++x)
                    data[pidx(x, L.ly, z)] = data[pidx(x, L.ly - 1, z)];
        }
        if (L.gz == 0) {
            for (size_t y = 0; y < L.ly; ++y)
                for (size_t x = 0; x < L.lx; ++x)
                    data[pidx(x, y, L.lz) - (L.lz + 1) * L.SZ] = data[pidx(x, y, 0)];
        }
        if (L.gz + L.lz == nz) {
            for (size_t y = 0; y < L.ly; ++y)
                for (size_t x = 0; x < L.lx; ++x)
                    data[pidx(x, y, L.lz)] = data[pidx(x, y, L.lz - 1)];
        }
    }

    // Pack + post all face exchanges.  Tags: link id (0=x,1=y,2=z pairs
    // encoded by sender direction; receiver expects opposite direction).
    void begin(const double* data) {
        nreq = 0;
        bool any = false;
        for (int d = 0; d < 6; ++d) if (nbr[d] != MPI_PROC_NULL) { any = true; break; }
        if (!any || L.lx == 0 || L.ly == 0 || L.lz == 0) return;
        for (int d = 0; d < 6; ++d)
            if (nbr[d] != MPI_PROC_NULL) packDir(data, d);
        for (int d = 0; d < 6; ++d) {
            if (nbr[d] == MPI_PROC_NULL) continue;
            MPI_Irecv(recvBuf[d].data(), static_cast<int>(cnt[d]), MPI_DOUBLE,
                      nbr[d], d ^ 1, cart, &req[nreq++]);
        }
        for (int d = 0; d < 6; ++d) {
            if (nbr[d] == MPI_PROC_NULL) continue;
            MPI_Isend(sendBuf[d].data(), static_cast<int>(cnt[d]), MPI_DOUBLE,
                      nbr[d], d, cart, &req[nreq++]);
        }
    }

    void end(double* data) {
        if (nreq > 0) MPI_Waitall(nreq, req, MPI_STATUSES_IGNORE);
        nreq = 0;
        for (int d = 0; d < 6; ++d)
            if (nbr[d] != MPI_PROC_NULL) unpackDir(data, d);
        fillPhysical(data);
    }
};

inline void interiorRange(const Local& L, size_t& z0, size_t& z1, size_t& y0, size_t& y1,
                          size_t& x0, size_t& x1) {
    auto rng = [](size_t n, size_t& a, size_t& b) {
        a = 1;
        b = (n > 1) ? n - 1 : 1;
        if (b < a) b = a;
    };
    rng(L.lz, z0, z1); rng(L.ly, y0, y1); rng(L.lx, x0, x1);
}

bool validateResult(const std::vector<double>& c, [[maybe_unused]] const size_t nx,
                    [[maybe_unused]] const size_t ny, [[maybe_unused]] const size_t nz) {
    for (const auto& val : c) {
        if (std::isnan(val) || std::isinf(val)) {
            printf("Validation failed: found NaN or Inf value\n");
            return false;
        }
    }
    double minVal = c[0];
    double maxVal = c[0];
    for (const auto& val : c) {
        minVal = std::min(minVal, val);
        maxVal = std::max(maxVal, val);
    }
    printf("Concentration range: [%.6f, %.6f]\n", minVal, maxVal);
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

}  // namespace

int main(int argc, char** argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    (void)provided;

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
    int parseRc = 0;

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
            parseRc = 1;
            break;
        }
    }
    if (parseRc != 0) {
        MPI_Finalize();
        return parseRc;
    }
    if (ny == 0) ny = nx;
    if (nz == 0) nz = nx;

    if (nx == 0 || ny == 0 || nz == 0) {
        if (isRoot) printf("Error: grid dimensions must be positive\n");
        MPI_Finalize();
        return 1;
    }

    // 3D Cartesian decomposition.  If no factorisation of `size' fits
    // the grid with non-empty bricks (e.g. prime size > every
    // dimension), fall back to the largest feasible sub-communicator;
    // surplus ranks idle instead of deadlocking on empty bricks.
    MPI_Comm workComm = MPI_COMM_WORLD;
    int dims[3];
    if (!chooseDims(size, nx, ny, nz, dims)) {
        int K = size;
        while (K > 1) {
            int td[3];
            if (chooseDims(K, nx, ny, nz, td)) break;
            --K;
        }
        MPI_Comm_split(MPI_COMM_WORLD, rank < K ? 0 : 1, rank, &workComm);
        if (rank >= K) {
            MPI_Comm_free(&workComm);
            MPI_Finalize();
            return 0;
        }
        MPI_Comm_size(workComm, &size);
        chooseDims(size, nx, ny, nz, dims);
    }
    const int periods[3] = {0, 0, 0};
    MPI_Comm cart = MPI_COMM_NULL;
    MPI_Cart_create(workComm, 3, dims, periods, 0, &cart);
    int cartRank = 0;
    MPI_Comm_rank(cart, &cartRank);
    int coords[3] = {0, 0, 0};
    MPI_Cart_coords(cart, cartRank, 3, coords);

    Local L;
    partition(nx, dims[0], coords[0], L.lx, L.gx);
    partition(ny, dims[1], coords[1], L.ly, L.gy);
    partition(nz, dims[2], coords[2], L.lz, L.gz);
    L.LX = L.lx + 2; L.LY = L.ly + 2; L.LZ = L.lz + 2;
    L.SY = L.LX;
    L.SZ = L.LX * L.LY;

    int nbr[6];
    for (int d = 0; d < 3; ++d) {
        for (int s = 0; s < 2; ++s) {
            const int dirIdx = 2 * d + s;  // 0:-,1:+ per dimension
            const int mc = coords[d] + (s == 0 ? -1 : 1);
            if (mc < 0 || mc >= dims[d]) {
                nbr[dirIdx] = MPI_PROC_NULL;
            } else {
                int nc[3] = {coords[0], coords[1], coords[2]};
                nc[d] = mc;
                MPI_Cart_rank(cart, nc, &nbr[dirIdx]);
            }
        }
    }

    if (isRoot) {
        printf("Cahn-Hilliard Phase Separation Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Time steps: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    const double dx = 1.0;
    const double dy = 1.0;
    const double dz = 1.0;
    const double dt = 0.01;
    const double e_AA = -(2.0 / 9.0);
    const double e_BB = -(2.0 / 9.0);
    const double e_AB = (2.0 / 9.0);
    const double gamma = 0.5;
    const double D = 1.0;

    const size_t gridSize = nx * ny * nz;
    const size_t paddedSize = L.LX * L.LY * L.LZ;

    std::vector<double> cold(paddedSize, 0.0), cnew(paddedSize, 0.0), mu(paddedSize, 0.0);

    if (isRoot) printf("Initializing concentration field...\n");
    {
        const size_t vol = gridSize;
        for (size_t z = 0; z < L.lz; ++z) {
            for (size_t y = 0; y < L.ly; ++y) {
                for (size_t x = 0; x < L.lx; ++x) {
                    const size_t gidx = (L.gz + z) * (nx * ny) + (L.gy + y) * nx + (L.gx + x);
                    const double pseudo = ((((gidx + 1) * 1299709) % vol) / static_cast<double>(vol));
                    cold[(z + 1) * L.SZ + (y + 1) * L.SY + (x + 1)] = -1.0 + 2.0 * pseudo;
                }
            }
        }
    }

    Halo halo;
    halo.init(cart, nbr, L, nx, ny, nz);

    size_t iz0, iz1, iy0, iy1, ix0, ix1;
    interiorRange(L, iz0, iz1, iy0, iy1, ix0, ix1);

    if (isRoot) printf("Running Cahn-Hilliard simulation...\n");
    MPI_Barrier(cart);
    const double tStart = MPI_Wtime();

    for (int t = 0; t < iterations; ++t) {
        // mu from c: exchange c halos, interior overlaps communication.
        halo.begin(cold.data());
        if (iz0 < iz1 && iy0 < iy1 && ix0 < ix1)
            computeMuRange(cold.data(), mu.data(), L, dx, dy, dz, gamma, e_AA, e_BB, e_AB,
                           iz0, iz1, iy0, iy1, ix0, ix1);
        halo.end(cold.data());
        forShell(L, [&](size_t z0, size_t z1, size_t y0, size_t y1, size_t x0, size_t x1) {
            computeMuRange(cold.data(), mu.data(), L, dx, dy, dz, gamma, e_AA, e_BB, e_AB,
                           z0, z1, y0, y1, x0, x1);
        });

        // cnew from mu: exchange mu halos, interior overlaps communication.
        halo.begin(mu.data());
        if (iz0 < iz1 && iy0 < iy1 && ix0 < ix1)
            computeUpdateRange(cold.data(), cnew.data(), mu.data(), L, D, dt, dx, dy, dz,
                               iz0, iz1, iy0, iy1, ix0, ix1);
        halo.end(mu.data());
        forShell(L, [&](size_t z0, size_t z1, size_t y0, size_t y1, size_t x0, size_t x1) {
            computeUpdateRange(cold.data(), cnew.data(), mu.data(), L, D, dt, dx, dy, dz,
                               z0, z1, y0, y1, x0, x1);
        });

        std::swap(cold, cnew);
    }

    MPI_Barrier(cart);
    const double tEnd = MPI_Wtime();
    const double elapsedSeconds = tEnd - tStart;
    double maxElapsedSeconds = 0.0;
    MPI_Reduce(&elapsedSeconds, &maxElapsedSeconds, 1, MPI_DOUBLE, MPI_MAX, 0, cart);
    const long durationMs = static_cast<long>(maxElapsedSeconds * 1000.0);

    int resultRc = 0;

    // Gather the global field on the root only when needed for output
    // or validation, reproducing the serial print_results input exactly.
    if (printResults || validate) {
        const size_t localVol = L.lx * L.ly * L.lz;
        std::vector<double> packed(localVol);
        {
            size_t k = 0;
            for (size_t z = 0; z < L.lz; ++z)
                for (size_t y = 0; y < L.ly; ++y) {
                    const double* src = &cold[(z + 1) * L.SZ + (y + 1) * L.SY + 1];
                    std::memcpy(&packed[k], src, L.lx * sizeof(double));
                    k += L.lx;
                }
        }
        std::vector<double> global;
        if (cartRank == 0) {
            global.assign(gridSize, 0.0);
            std::vector<double> buf;
            for (int s = 0; s < size; ++s) {
                int sc[3] = {0, 0, 0};
                MPI_Cart_coords(cart, s, 3, sc);
                size_t slx, sly, slz, sgx, sgy, sgz;
                partition(nx, dims[0], sc[0], slx, sgx);
                partition(ny, dims[1], sc[1], sly, sgy);
                partition(nz, dims[2], sc[2], slz, sgz);
                const size_t svol = slx * sly * slz;
                if (s == 0) {
                    buf = packed;
                } else {
                    buf.assign(svol, 0.0);
                    if (svol > 0)
                        MPI_Recv(buf.data(), static_cast<int>(svol), MPI_DOUBLE, s, 99, cart,
                                 MPI_STATUS_IGNORE);
                }
                size_t k = 0;
                for (size_t z = 0; z < slz; ++z)
                    for (size_t y = 0; y < sly; ++y) {
                        double* dst = &global[(sgz + z) * (nx * ny) + (sgy + y) * nx + sgx];
                        std::memcpy(dst, &buf[k], slx * sizeof(double));
                        k += slx;
                    }
            }
        } else {
            if (localVol > 0)
                MPI_Send(packed.data(), static_cast<int>(localVol), MPI_DOUBLE, 0, 99, cart);
        }

        if (cartRank == 0) {
            double cellUpdates = static_cast<double>(gridSize) * iterations;
            double mcups = cellUpdates / (durationMs / 1000.0) / 1e6;
            printf("Computation time: %ld ms\n", durationMs);
            printf("Performance: %.3f MCellUpdates/s\n", mcups);
            if (printResults) print_results(global, "Concentration");
            if (validate) {
                printf("Validating result...\n");
                const bool valid = validateResult(global, nx, ny, nz);
                if (valid) {
                    printf("Validation: PASSED\n");
                    resultRc = 0;
                } else {
                    printf("Validation: FAILED\n");
                    resultRc = 1;
                }
            }
        }
        MPI_Bcast(&resultRc, 1, MPI_INT, 0, cart);
    } else {
        if (isRoot) {
            double cellUpdates = static_cast<double>(gridSize) * iterations;
            double mcups = cellUpdates / (durationMs / 1000.0) / 1e6;
            printf("Computation time: %ld ms\n", durationMs);
            printf("Performance: %.3f MCellUpdates/s\n", mcups);
        }
    }

    MPI_Comm_free(&cart);
    if (workComm != MPI_COMM_WORLD) MPI_Comm_free(&workComm);
    MPI_Finalize();
    return resultRc;
}
