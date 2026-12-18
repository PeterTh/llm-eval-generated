#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

namespace {

constexpr int NDIM = 3;

struct Decomposition {
    int dims[NDIM];
    int activeRanks;
    size_t nx, ny, nz;
};

bool findBestForProduct(const size_t nx, const size_t ny, const size_t nz,
                        const size_t product, int bestDims[NDIM], double& bestScore) {
    bool found = false;
    double best = std::numeric_limits<double>::infinity();
    const size_t maxA = std::min(nx, product);
    for (size_t a = 1; a <= maxA; ++a) {
        if (product % a != 0) continue;
        const size_t rem = product / a;
        const size_t maxB = std::min(ny, rem);
        for (size_t b = 1; b <= maxB; ++b) {
            if (rem % b != 0) continue;
            const size_t c = rem / b;
            if (c == 0 || c > nz) continue;
            const double score = static_cast<double>(a) / static_cast<double>(nx) +
                                 static_cast<double>(b) / static_cast<double>(ny) +
                                 static_cast<double>(c) / static_cast<double>(nz);
            if (!found || score < best) {
                found = true;
                best = score;
                bestDims[0] = static_cast<int>(a);
                bestDims[1] = static_cast<int>(b);
                bestDims[2] = static_cast<int>(c);
            }
        }
    }
    if (found) bestScore = best;
    return found;
}

Decomposition chooseDecomposition(const size_t nx, const size_t ny, const size_t nz, const int nprocs) {
    Decomposition dec{};
    dec.nx = nx;
    dec.ny = ny;
    dec.nz = nz;

    int dims[NDIM] = {1, 1, 1};
    double score = 0.0;
    const size_t p = static_cast<size_t>(nprocs);

    if (findBestForProduct(nx, ny, nz, p, dims, score)) {
        dec.dims[0] = dims[0];
        dec.dims[1] = dims[1];
        dec.dims[2] = dims[2];
        dec.activeRanks = nprocs;
        return dec;
    }

    const size_t volume = nx * ny * nz;
    size_t maxProduct = std::min(p, volume);
    for (size_t q = maxProduct; q >= 1; --q) {
        if (findBestForProduct(nx, ny, nz, q, dims, score)) {
            dec.dims[0] = dims[0];
            dec.dims[1] = dims[1];
            dec.dims[2] = dims[2];
            dec.activeRanks = static_cast<int>(q);
            return dec;
        }
        if (q == 1) break;
    }

    dec.dims[0] = 1;
    dec.dims[1] = 1;
    dec.dims[2] = 1;
    dec.activeRanks = 1;
    return dec;
}

inline void blockRange(const size_t n, const int coord, const int dim,
                       size_t& start, size_t& len) {
    start = (n * static_cast<size_t>(coord)) / static_cast<size_t>(dim);
    const size_t end = (n * static_cast<size_t>(coord + 1)) / static_cast<size_t>(dim);
    len = end - start;
}

struct LocalGrid {
    size_t x0, y0, z0;
    size_t lx, ly, lz;
    size_t sx, sy, sz;
    size_t sxy;

    inline size_t index(const size_t i, const size_t j, const size_t k) const noexcept {
        return (k * sy + j) * sx + i;
    }
};

struct HaloWorkspace {
    std::vector<double> sendL[NDIM];
    std::vector<double> sendR[NDIM];
    std::vector<double> recvL[NDIM];
    std::vector<double> recvR[NDIM];
    size_t count[NDIM];

    void allocate(const LocalGrid& g) {
        count[0] = g.ly * g.lz;
        count[1] = g.lx * g.lz;
        count[2] = g.lx * g.ly;
        for (int d = 0; d < NDIM; ++d) {
            sendL[d].resize(count[d]);
            sendR[d].resize(count[d]);
            recvL[d].resize(count[d]);
            recvR[d].resize(count[d]);
        }
    }
};

inline void packFace(const std::vector<double>& a, const LocalGrid& g,
                     const int dim, const bool highFace, double* buf) {
    size_t p = 0;
    if (dim == 0) {
        const size_t iFace = highFace ? g.lx : 1;
        for (size_t k = 1; k <= g.lz; ++k) {
            for (size_t j = 1; j <= g.ly; ++j) {
                buf[p++] = a[(k * g.sy + j) * g.sx + iFace];
            }
        }
    } else if (dim == 1) {
        const size_t jFace = highFace ? g.ly : 1;
        for (size_t k = 1; k <= g.lz; ++k) {
            for (size_t i = 1; i <= g.lx; ++i) {
                buf[p++] = a[(k * g.sy + jFace) * g.sx + i];
            }
        }
    } else {
        const size_t kFace = highFace ? g.lz : 1;
        for (size_t j = 1; j <= g.ly; ++j) {
            for (size_t i = 1; i <= g.lx; ++i) {
                buf[p++] = a[(kFace * g.sy + j) * g.sx + i];
            }
        }
    }
}

inline void unpackFace(std::vector<double>& a, const LocalGrid& g,
                       const int dim, const bool highGhost, const double* buf) {
    size_t p = 0;
    if (dim == 0) {
        const size_t iGhost = highGhost ? g.lx + 1 : 0;
        for (size_t k = 1; k <= g.lz; ++k) {
            for (size_t j = 1; j <= g.ly; ++j) {
                a[(k * g.sy + j) * g.sx + iGhost] = buf[p++];
            }
        }
    } else if (dim == 1) {
        const size_t jGhost = highGhost ? g.ly + 1 : 0;
        for (size_t k = 1; k <= g.lz; ++k) {
            for (size_t i = 1; i <= g.lx; ++i) {
                a[(k * g.sy + jGhost) * g.sx + i] = buf[p++];
            }
        }
    } else {
        const size_t kGhost = highGhost ? g.lz + 1 : 0;
        for (size_t j = 1; j <= g.ly; ++j) {
            for (size_t i = 1; i <= g.lx; ++i) {
                a[(kGhost * g.sy + j) * g.sx + i] = buf[p++];
            }
        }
    }
}

inline void clampBoundaryGhosts(std::vector<double>& a, const LocalGrid& g, const int dim, const bool highSide) {
    if (dim == 0) {
        const size_t iSrc = highSide ? g.lx : 1;
        const size_t iDst = highSide ? g.lx + 1 : 0;
        for (size_t k = 1; k <= g.lz; ++k) {
            for (size_t j = 1; j <= g.ly; ++j) {
                a[(k * g.sy + j) * g.sx + iDst] = a[(k * g.sy + j) * g.sx + iSrc];
            }
        }
    } else if (dim == 1) {
        const size_t jSrc = highSide ? g.ly : 1;
        const size_t jDst = highSide ? g.ly + 1 : 0;
        for (size_t k = 1; k <= g.lz; ++k) {
            for (size_t i = 1; i <= g.lx; ++i) {
                a[(k * g.sy + jDst) * g.sx + i] = a[(k * g.sy + jSrc) * g.sx + i];
            }
        }
    } else {
        const size_t kSrc = highSide ? g.lz : 1;
        const size_t kDst = highSide ? g.lz + 1 : 0;
        for (size_t j = 1; j <= g.ly; ++j) {
            for (size_t i = 1; i <= g.lx; ++i) {
                a[(kDst * g.sy + j) * g.sx + i] = a[(kSrc * g.sy + j) * g.sx + i];
            }
        }
    }
}

void exchangeHalos(std::vector<double>& a, const LocalGrid& g, HaloWorkspace& ws,
                   const int nbrLeft[NDIM], const int nbrRight[NDIM], MPI_Comm comm) {
    MPI_Request reqs[12];
    int reqCount = 0;

    for (int d = 0; d < NDIM; ++d) {
        const int tagLeftSend = d * 2;
        const int tagRightSend = d * 2 + 1;
        const int count = static_cast<int>(ws.count[d]);

        if (nbrLeft[d] != MPI_PROC_NULL) {
            MPI_Irecv(ws.recvL[d].data(), count, MPI_DOUBLE, nbrLeft[d],
                      tagRightSend, comm, &reqs[reqCount++]);
        }
        if (nbrRight[d] != MPI_PROC_NULL) {
            MPI_Irecv(ws.recvR[d].data(), count, MPI_DOUBLE, nbrRight[d],
                      tagLeftSend, comm, &reqs[reqCount++]);
        }
    }

    for (int d = 0; d < NDIM; ++d) {
        const int tagLeftSend = d * 2;
        const int tagRightSend = d * 2 + 1;
        const int count = static_cast<int>(ws.count[d]);

        if (nbrLeft[d] != MPI_PROC_NULL) {
            packFace(a, g, d, false, ws.sendL[d].data());
            MPI_Isend(ws.sendL[d].data(), count, MPI_DOUBLE, nbrLeft[d],
                      tagLeftSend, comm, &reqs[reqCount++]);
        }
        if (nbrRight[d] != MPI_PROC_NULL) {
            packFace(a, g, d, true, ws.sendR[d].data());
            MPI_Isend(ws.sendR[d].data(), count, MPI_DOUBLE, nbrRight[d],
                      tagRightSend, comm, &reqs[reqCount++]);
        }
    }

    if (reqCount > 0) {
        MPI_Waitall(reqCount, reqs, MPI_STATUSES_IGNORE);
    }

    for (int d = 0; d < NDIM; ++d) {
        if (nbrLeft[d] != MPI_PROC_NULL) {
            unpackFace(a, g, d, false, ws.recvL[d].data());
        } else {
            clampBoundaryGhosts(a, g, d, false);
        }
        if (nbrRight[d] != MPI_PROC_NULL) {
            unpackFace(a, g, d, true, ws.recvR[d].data());
        } else {
            clampBoundaryGhosts(a, g, d, true);
        }
    }
}

inline double computeLaplacianLocal(const std::vector<double>& c, const LocalGrid& g,
                                    const double dx, const double dy, const double dz,
                                    const size_t idx) {
    const double c0 = c[idx];
    const double cxx = (c[idx + 1] + c[idx - 1] - 2.0 * c0) / (dx * dx);
    const double cyy = (c[idx + g.sx] + c[idx - g.sx] - 2.0 * c0) / (dy * dy);
    const double czz = (c[idx + g.sxy] + c[idx - g.sxy] - 2.0 * c0) / (dz * dz);
    return cxx + cyy + czz;
}

void computeChemicalPotential(const std::vector<double>& c, std::vector<double>& mu,
                              const LocalGrid& g,
                              const double dx, const double dy, const double dz,
                              const double gamma, const double e_AA, const double e_BB, const double e_AB) {
    for (size_t k = 1; k <= g.lz; ++k) {
        for (size_t j = 1; j <= g.ly; ++j) {
            const size_t row = (k * g.sy + j) * g.sx;
            for (size_t i = 1; i <= g.lx; ++i) {
                const size_t idx = row + i;
                const double cv = c[idx];
                mu[idx] = 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB)
                         + 3.0 * cv + cv * cv * cv
                         - gamma * computeLaplacianLocal(c, g, dx, dy, dz, idx);
            }
        }
    }
}

void cahnHilliardUpdate(std::vector<double>& cnew, const std::vector<double>& cold,
                        const std::vector<double>& mu, const LocalGrid& g,
                        const double D, const double dt, const double dx, const double dy, const double dz) {
    for (size_t k = 1; k <= g.lz; ++k) {
        for (size_t j = 1; j <= g.ly; ++j) {
            const size_t row = (k * g.sy + j) * g.sx;
            for (size_t i = 1; i <= g.lx; ++i) {
                const size_t idx = row + i;
                cnew[idx] = cold[idx] + dt * D * computeLaplacianLocal(mu, g, dx, dy, dz, idx);
            }
        }
    }
}

void initializeConcentration(std::vector<double>& c, const LocalGrid& g,
                             const size_t nx, const size_t ny, const size_t nz) {
    const size_t vol = nx * ny * nz;
    for (size_t k = 1; k <= g.lz; ++k) {
        const size_t z = g.z0 + (k - 1);
        for (size_t j = 1; j <= g.ly; ++j) {
            const size_t y = g.y0 + (j - 1);
            const size_t row = (k * g.sy + j) * g.sx;
            for (size_t i = 1; i <= g.lx; ++i) {
                const size_t x = g.x0 + (i - 1);
                const size_t linear_id = z * (nx * ny) + y * nx + x;
                const double pseudo = ((((linear_id + 1) * 1299709) % vol) / static_cast<double>(vol));
                c[row + i] = -1.0 + 2.0 * pseudo;
            }
        }
    }
}

void gatherConcentration(std::vector<double>& global, const std::vector<double>& local,
                         const LocalGrid& g, const Decomposition& dec,
                         MPI_Comm comm, const int rank, const int nprocs,
                         const size_t nx, const size_t ny, const size_t nz) {
    const size_t localCount = g.lx * g.ly * g.lz;
    std::vector<double> localFlat(localCount);
    size_t pos = 0;
    for (size_t k = 1; k <= g.lz; ++k) {
        for (size_t j = 1; j <= g.ly; ++j) {
            const size_t row = (k * g.sy + j) * g.sx;
            for (size_t i = 1; i <= g.lx; ++i) {
                localFlat[pos++] = local[row + i];
            }
        }
    }

    std::vector<int> counts(nprocs), displs(nprocs);
    int total = 0;
    for (int r = 0; r < nprocs; ++r) {
        int coords[NDIM];
        MPI_Cart_coords(comm, r, NDIM, coords);
        size_t xs, ys, zs, xl, yl, zl;
        blockRange(nx, coords[0], dec.dims[0], xs, xl);
        blockRange(ny, coords[1], dec.dims[1], ys, yl);
        blockRange(nz, coords[2], dec.dims[2], zs, zl);
        counts[r] = static_cast<int>(xl * yl * zl);
        displs[r] = total;
        total += counts[r];
    }

    std::vector<double> gathered;
    double* recvPtr = nullptr;
    int* countPtr = nullptr;
    int* displPtr = nullptr;
    if (rank == 0) {
        gathered.resize(static_cast<size_t>(total));
        recvPtr = gathered.data();
        countPtr = counts.data();
        displPtr = displs.data();
    }

    MPI_Gatherv(localFlat.data(), static_cast<int>(localCount), MPI_DOUBLE,
                recvPtr, countPtr, displPtr, MPI_DOUBLE, 0, comm);

    if (rank == 0) {
        global.assign(nx * ny * nz, 0.0);
        for (int r = 0; r < nprocs; ++r) {
            int coords[NDIM];
            MPI_Cart_coords(comm, r, NDIM, coords);
            size_t x0, y0, z0, lx, ly, lz;
            blockRange(nx, coords[0], dec.dims[0], x0, lx);
            blockRange(ny, coords[1], dec.dims[1], y0, ly);
            blockRange(nz, coords[2], dec.dims[2], z0, lz);
            const double* src = gathered.data() + displs[r];
            size_t p = 0;
            for (size_t k = 0; k < lz; ++k) {
                for (size_t j = 0; j < ly; ++j) {
                    for (size_t i = 0; i < lx; ++i) {
                        const size_t gidx = (z0 + k) * (ny * nx) + (y0 + j) * nx + (x0 + i);
                        global[gidx] = src[p++];
                    }
                }
            }
        }
    }
}

bool validateResult(const std::vector<double>& c, const size_t nx, const size_t ny, const size_t nz) {
    (void)nx;
    (void)ny;
    (void)nz;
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

} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int worldRank = 0;
    int worldSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &worldRank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);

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
            if (worldRank == 0) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (worldRank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    if (ny == 0) ny = nx;
    if (nz == 0) nz = nx;

    const Decomposition dec = chooseDecomposition(nx, ny, nz, worldSize);
    const bool active = worldRank < dec.activeRanks;

    MPI_Comm activeComm = MPI_COMM_NULL;
    MPI_Comm_split(MPI_COMM_WORLD, active ? 0 : MPI_UNDEFINED, worldRank, &activeComm);
    if (!active) {
        MPI_Finalize();
        return 0;
    }

    const int periods[NDIM] = {0, 0, 0};
    MPI_Comm cartComm = MPI_COMM_NULL;
    MPI_Cart_create(activeComm, NDIM, dec.dims, periods, 0, &cartComm);
    MPI_Comm_free(&activeComm);

    int rank = 0;
    int nprocs = 1;
    MPI_Comm_rank(cartComm, &rank);
    MPI_Comm_size(cartComm, &nprocs);

    int coords[NDIM];
    MPI_Cart_coords(cartComm, rank, NDIM, coords);

    LocalGrid grid{};
    blockRange(nx, coords[0], dec.dims[0], grid.x0, grid.lx);
    blockRange(ny, coords[1], dec.dims[1], grid.y0, grid.ly);
    blockRange(nz, coords[2], dec.dims[2], grid.z0, grid.lz);
    grid.sx = grid.lx + 2;
    grid.sy = grid.ly + 2;
    grid.sz = grid.lz + 2;
    grid.sxy = grid.sx * grid.sy;

    int nbrLeft[NDIM];
    int nbrRight[NDIM];
    for (int d = 0; d < NDIM; ++d) {
        MPI_Cart_shift(cartComm, d, 1, &nbrLeft[d], &nbrRight[d]);
    }

    HaloWorkspace halo;
    halo.allocate(grid);

    if (rank == 0) {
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
    const size_t localSize = grid.sx * grid.sy * grid.sz;

    std::vector<double> cold(localSize, 0.0);
    std::vector<double> cnew(localSize, 0.0);
    std::vector<double> mu(localSize, 0.0);

    if (rank == 0) printf("Initializing concentration field...\n");
    initializeConcentration(cold, grid, nx, ny, nz);

    if (rank == 0) printf("Running Cahn-Hilliard simulation...\n");

    MPI_Barrier(cartComm);
    auto start = std::chrono::high_resolution_clock::now();

    for (int t = 0; t < iterations; ++t) {
        exchangeHalos(cold, grid, halo, nbrLeft, nbrRight, cartComm);
        computeChemicalPotential(cold, mu, grid, dx, dy, dz, gamma, e_AA, e_BB, e_AB);
        exchangeHalos(mu, grid, halo, nbrLeft, nbrRight, cartComm);
        cahnHilliardUpdate(cnew, cold, mu, grid, D, dt, dx, dy, dz);
        std::swap(cold, cnew);
    }

    MPI_Barrier(cartComm);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    long local_ms = duration.count();
    long max_ms = 0;
    MPI_Reduce(&local_ms, &max_ms, 1, MPI_LONG, MPI_MAX, 0, cartComm);

    if (rank == 0) {
        printf("Computation time: %ld ms\n", max_ms);
        const double cellUpdates = static_cast<double>(gridSize) * iterations;
        const double mcups = cellUpdates / (static_cast<double>(max_ms) / 1000.0) / 1e6;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
    }

    std::vector<double> globalResult;
    if (printResults || validate) {
        gatherConcentration(globalResult, cold, grid, dec, cartComm, rank, nprocs, nx, ny, nz);
    }

    if (rank == 0 && printResults) {
        print_results(globalResult, "Concentration");
    }

    if (validate) {
        int valid = 1;
        if (rank == 0) {
            printf("Validating result...\n");
            valid = validateResult(globalResult, nx, ny, nz) ? 1 : 0;
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
            }
        }
        MPI_Bcast(&valid, 1, MPI_INT, 0, cartComm);
        MPI_Comm_free(&cartComm);
        MPI_Finalize();
        return valid ? 0 : 1;
    }

    MPI_Comm_free(&cartComm);
    MPI_Finalize();
    return 0;
}
