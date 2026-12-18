#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

// 3D index calculation
inline constexpr size_t idx3(const size_t x, const size_t y, const size_t z, const size_t nx, const size_t ny) noexcept {
    return z * (nx * ny) + y * nx + x;
}

// Compute the spatial grid decomposition for one dimension
inline void blockInfo(const int coord, const int dim, const size_t n,
                      size_t& offset, size_t& len) noexcept {
    const size_t d = static_cast<size_t>(dim);
    const size_t c = static_cast<size_t>(coord);
    const size_t base = n / d;
    const size_t rem = n % d;
    offset = c * base + (c < rem ? c : rem);
    len = base + (c < rem ? 1 : 0);
}

// Pick a balanced 3D processor grid whose dimensions divide nprocs
void chooseProcessGrid(const int nprocs, const size_t nx, const size_t ny, const size_t nz, int dims[3]) {
    int best[3] = {1, 1, nprocs};
    double bestScore = 1e300;
    bool found = false;

    for (int dx = 1; dx <= nprocs; ++dx) {
        if (nprocs % dx != 0) continue;
        const int rem = nprocs / dx;
        for (int dy = 1; dy <= rem; ++dy) {
            if (rem % dy != 0) continue;
            const int dz = rem / dy;
            if (static_cast<size_t>(dx) > nx || static_cast<size_t>(dy) > ny ||
                static_cast<size_t>(dz) > nz) {
                continue;
            }
            const double score = static_cast<double>(dx) / static_cast<double>(nx) +
                                 static_cast<double>(dy) / static_cast<double>(ny) +
                                 static_cast<double>(dz) / static_cast<double>(nz);
            if (!found || score < bestScore - 1e-12) {
                found = true;
                bestScore = score;
                best[0] = dx;
                best[1] = dy;
                best[2] = dz;
            }
        }
    }

    dims[0] = best[0];
    dims[1] = best[1];
    dims[2] = best[2];
}

void createFaceType(MPI_Datatype* type,
                    const int nzp, const int nyp, const int nxp,
                    const int subz, const int suby, const int subx,
                    const int startz, const int starty, const int startx) {
    const int sizes[3] = {nzp, nyp, nxp};
    const int subsizes[3] = {subz, suby, subx};
    const int starts[3] = {startz, starty, startx};
    MPI_Type_create_subarray(3, sizes, subsizes, starts, MPI_ORDER_C, MPI_DOUBLE, type);
    MPI_Type_commit(type);
}

// Compute chemical potential on a padded local block
void computeChemicalPotential(const double* c, double* mu,
                              const size_t lx, const size_t ly, const size_t lz,
                              const size_t sy, const size_t sz,
                              const double invDx2, const double invDy2, const double invDz2,
                              const double gamma, const double e_AA, const double e_BB, const double e_AB) {
    for (size_t k = 1; k <= lz; ++k) {
        for (size_t j = 1; j <= ly; ++j) {
            const size_t row = k * sz + j * sy;
            for (size_t i = 1; i <= lx; ++i) {
                const size_t idx = row + i;
                const double cv = c[idx];

                const double cxx = (c[idx + 1] + c[idx - 1] - 2.0 * cv) * invDx2;
                const double cyy = (c[idx + sy] + c[idx - sy] - 2.0 * cv) * invDy2;
                const double czz = (c[idx + sz] + c[idx - sz] - 2.0 * cv) * invDz2;
                const double lap = cxx + cyy + czz;

                mu[idx] = 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB)
                         + 3.0 * cv + cv * cv * cv
                         - gamma * lap;
            }
        }
    }
}

// Cahn-Hilliard update step on a padded local block
void cahnHilliardUpdate(double* cnew, const double* cold, const double* mu,
                        const size_t lx, const size_t ly, const size_t lz,
                        const size_t sy, const size_t sz,
                        const double invDx2, const double invDy2, const double invDz2,
                        const double D, const double dt) {
    for (size_t k = 1; k <= lz; ++k) {
        for (size_t j = 1; j <= ly; ++j) {
            const size_t row = k * sz + j * sy;
            for (size_t i = 1; i <= lx; ++i) {
                const size_t idx = row + i;
                const double muv = mu[idx];

                const double cxx = (mu[idx + 1] + mu[idx - 1] - 2.0 * muv) * invDx2;
                const double cyy = (mu[idx + sy] + mu[idx - sy] - 2.0 * muv) * invDy2;
                const double czz = (mu[idx + sz] + mu[idx - sz] - 2.0 * muv) * invDz2;

                cnew[idx] = cold[idx] + dt * D * (cxx + cyy + czz);
            }
        }
    }
}

// Initialize concentration field for a local block, using global coordinates
void initializeConcentration(double* c, const size_t lx, const size_t ly, const size_t lz,
                             const size_t sy, const size_t sz,
                             const size_t ox, const size_t oy, const size_t oz,
                             const size_t nx, const size_t ny, const size_t nz) {
    const size_t vol = nx * ny * nz;
    const size_t nxy = nx * ny;

    for (size_t k = 1; k <= lz; ++k) {
        const size_t gz = oz + (k - 1);
        for (size_t j = 1; j <= ly; ++j) {
            const size_t gy = oy + (j - 1);
            const size_t row = k * sz + j * sy;
            const size_t globalRow = gz * nxy + gy * nx;
            for (size_t i = 1; i <= lx; ++i) {
                const size_t gx = ox + (i - 1);
                const size_t idx = row + i;
                // Generate pseudo-random value in [-1, 1]
                const size_t linear_id = globalRow + gx;
                const double pseudo = ((((linear_id + 1) * 1299709) % vol) / static_cast<double>(vol));
                c[idx] = -1.0 + 2.0 * pseudo;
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
    const double invDx2 = 1.0 / (dx * dx);
    const double invDy2 = 1.0 / (dy * dy);
    const double invDz2 = 1.0 / (dz * dz);

    const size_t gridSize = nx * ny * nz;

    // Create 3D Cartesian process grid
    int dims[3] = {1, 1, 1};
    chooseProcessGrid(nprocs, nx, ny, nz, dims);
    const int periods[3] = {0, 0, 0};
    MPI_Comm cart = MPI_COMM_WORLD;
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 0, &cart);

    int coords[3] = {0, 0, 0};
    MPI_Cart_coords(cart, rank, 3, coords);

    int xm = MPI_PROC_NULL, xp = MPI_PROC_NULL;
    int ym = MPI_PROC_NULL, yp = MPI_PROC_NULL;
    int zm = MPI_PROC_NULL, zp = MPI_PROC_NULL;
    MPI_Cart_shift(cart, 0, 1, &xm, &xp);
    MPI_Cart_shift(cart, 1, 1, &ym, &yp);
    MPI_Cart_shift(cart, 2, 1, &zm, &zp);

    size_t ox = 0, oy = 0, oz = 0;
    size_t lx = 0, ly = 0, lz = 0;
    blockInfo(coords[0], dims[0], nx, ox, lx);
    blockInfo(coords[1], dims[1], ny, oy, ly);
    blockInfo(coords[2], dims[2], nz, oz, lz);

    const size_t nxp = lx + 2;
    const size_t nyp = ly + 2;
    const size_t nzp = lz + 2;
    const size_t sy = nxp;
    const size_t sz = nyp * nxp;
    const size_t paddedSize = nzp * sz;

    // Allocate padded arrays
    std::vector<double> cold(paddedSize);
    std::vector<double> cnew(paddedSize);
    std::vector<double> mu(paddedSize);

    // Create face datatypes for halo exchanges
    MPI_Datatype xMinSend, xMaxSend, xMinGhost, xMaxGhost;
    MPI_Datatype yMinSend, yMaxSend, yMinGhost, yMaxGhost;
    MPI_Datatype zMinSend, zMaxSend, zMinGhost, zMaxGhost;

    const int nzpI = static_cast<int>(nzp);
    const int nypI = static_cast<int>(nyp);
    const int nxpI = static_cast<int>(nxp);
    const int lzI = static_cast<int>(lz);
    const int lyI = static_cast<int>(ly);
    const int lxI = static_cast<int>(lx);

    createFaceType(&xMinSend,  nzpI, nypI, nxpI, lzI, lyI, 1, 1, 1, 1);
    createFaceType(&xMaxSend,  nzpI, nypI, nxpI, lzI, lyI, 1, 1, 1, lxI);
    createFaceType(&xMinGhost, nzpI, nypI, nxpI, lzI, lyI, 1, 1, 1, 0);
    createFaceType(&xMaxGhost, nzpI, nypI, nxpI, lzI, lyI, 1, 1, 1, lxI + 1);

    createFaceType(&yMinSend,  nzpI, nypI, nxpI, lzI, 1, lxI, 1, 1, 1);
    createFaceType(&yMaxSend,  nzpI, nypI, nxpI, lzI, 1, lxI, 1, lyI, 1);
    createFaceType(&yMinGhost, nzpI, nypI, nxpI, lzI, 1, lxI, 1, 0, 1);
    createFaceType(&yMaxGhost, nzpI, nypI, nxpI, lzI, 1, lxI, 1, lyI + 1, 1);

    createFaceType(&zMinSend,  nzpI, nypI, nxpI, 1, lyI, lxI, 1, 1, 1);
    createFaceType(&zMaxSend,  nzpI, nypI, nxpI, 1, lyI, lxI, lzI, 1, 1);
    createFaceType(&zMinGhost, nzpI, nypI, nxpI, 1, lyI, lxI, 0, 1, 1);
    createFaceType(&zMaxGhost, nzpI, nypI, nxpI, 1, lyI, lxI, lzI + 1, 1, 1);

    // Exchange halo layers of a padded array using nonblocking messages
    auto exchangeHalos = [&](std::vector<double>& field) {
        double* p = field.data();
        MPI_Request reqs[12];
        int nreq = 0;

        MPI_Irecv(p, 1, xMaxGhost, xp, 10, cart, &reqs[nreq++]);
        MPI_Isend(p, 1, xMinSend, xm, 10, cart, &reqs[nreq++]);
        MPI_Irecv(p, 1, xMinGhost, xm, 11, cart, &reqs[nreq++]);
        MPI_Isend(p, 1, xMaxSend, xp, 11, cart, &reqs[nreq++]);

        MPI_Irecv(p, 1, yMaxGhost, yp, 12, cart, &reqs[nreq++]);
        MPI_Isend(p, 1, yMinSend, ym, 12, cart, &reqs[nreq++]);
        MPI_Irecv(p, 1, yMinGhost, ym, 13, cart, &reqs[nreq++]);
        MPI_Isend(p, 1, yMaxSend, yp, 13, cart, &reqs[nreq++]);

        MPI_Irecv(p, 1, zMaxGhost, zp, 14, cart, &reqs[nreq++]);
        MPI_Isend(p, 1, zMinSend, zm, 14, cart, &reqs[nreq++]);
        MPI_Irecv(p, 1, zMinGhost, zm, 15, cart, &reqs[nreq++]);
        MPI_Isend(p, 1, zMaxSend, zp, 15, cart, &reqs[nreq++]);

        MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);

        // Clamped boundary conditions at global domain edges
        if (coords[0] == 0) {
            for (size_t k = 1; k <= lz; ++k) {
                for (size_t j = 1; j <= ly; ++j) {
                    const size_t row = k * sz + j * sy;
                    p[row] = p[row + 1];
                }
            }
        }
        if (coords[0] == dims[0] - 1) {
            for (size_t k = 1; k <= lz; ++k) {
                for (size_t j = 1; j <= ly; ++j) {
                    const size_t row = k * sz + j * sy;
                    p[row + lx + 1] = p[row + lx];
                }
            }
        }
        if (coords[1] == 0) {
            for (size_t k = 1; k <= lz; ++k) {
                for (size_t i = 1; i <= lx; ++i) {
                    const size_t row = k * sz + i;
                    p[row] = p[row + sy];
                }
            }
        }
        if (coords[1] == dims[1] - 1) {
            for (size_t k = 1; k <= lz; ++k) {
                for (size_t i = 1; i <= lx; ++i) {
                    const size_t row = k * sz + i;
                    p[row + (ly + 1) * sy] = p[row + ly * sy];
                }
            }
        }
        if (coords[2] == 0) {
            for (size_t j = 1; j <= ly; ++j) {
                for (size_t i = 1; i <= lx; ++i) {
                    const size_t idx = j * sy + i;
                    p[idx] = p[idx + sz];
                }
            }
        }
        if (coords[2] == dims[2] - 1) {
            for (size_t j = 1; j <= ly; ++j) {
                for (size_t i = 1; i <= lx; ++i) {
                    const size_t idx = j * sy + i;
                    p[idx + (lz + 1) * sz] = p[idx + lz * sz];
                }
            }
        }
    };

    // Initialize concentration field
    if (rank == 0) printf("Initializing concentration field...\n");
    initializeConcentration(cold.data(), lx, ly, lz, sy, sz, ox, oy, oz, nx, ny, nz);
    exchangeHalos(cold);

    // Run simulation
    if (rank == 0) printf("Running Cahn-Hilliard simulation...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const auto start = std::chrono::high_resolution_clock::now();

    for (int t = 0; t < iterations; ++t) {
        // Compute chemical potential
        computeChemicalPotential(cold.data(), mu.data(), lx, ly, lz, sy, sz,
                                 invDx2, invDy2, invDz2, gamma, e_AA, e_BB, e_AB);

        // Exchange chemical potential halos
        exchangeHalos(mu);

        // Update concentration
        cahnHilliardUpdate(cnew.data(), cold.data(), mu.data(),
                           lx, ly, lz, sy, sz, invDx2, invDy2, invDz2, D, dt);

        // Swap buffers
        std::swap(cold, cnew);

        // Prepare halo for next iteration
        if (t + 1 < iterations) {
            exchangeHalos(cold);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const auto end = std::chrono::high_resolution_clock::now();
    const auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    const long local_ms = duration.count();
    long global_ms = 0;
    MPI_Reduce(&local_ms, &global_ms, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Computation time: %ld ms\n", global_ms);

        // Calculate performance
        double cellUpdates = (double)gridSize * iterations;
        double mcups = cellUpdates / (global_ms / 1000.0) / 1e6;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
    }

    // Build local packed interior and per-rank block layout information
    auto blockForRank = [&](int r, size_t& rox, size_t& roy, size_t& roz,
                            size_t& rlx, size_t& rly, size_t& rlz) {
        int rc[3] = {0, 0, 0};
        MPI_Cart_coords(cart, r, 3, rc);
        blockInfo(rc[0], dims[0], nx, rox, rlx);
        blockInfo(rc[1], dims[1], ny, roy, rly);
        blockInfo(rc[2], dims[2], nz, roz, rlz);
    };

    // Print results for external validation
    if (printResults) {
        const size_t localCount = lx * ly * lz;
        std::vector<double> local(localCount);
        size_t q = 0;
        for (size_t k = 1; k <= lz; ++k) {
            for (size_t j = 1; j <= ly; ++j) {
                const size_t row = k * sz + j * sy + 1;
                for (size_t i = 0; i < lx; ++i) {
                    local[q++] = cold[row + i];
                }
            }
        }

        std::vector<int> recvCounts(nprocs, 0);
        std::vector<int> displs(nprocs, 0);
        int total = 0;
        for (int r = 0; r < nprocs; ++r) {
            size_t rox, roy, roz, rlx, rly, rlz;
            blockForRank(r, rox, roy, roz, rlx, rly, rlz);
            const int cnt = static_cast<int>(rlx * rly * rlz);
            recvCounts[r] = cnt;
            displs[r] = total;
            total += cnt;
        }

        std::vector<double> gathered;
        if (rank == 0) gathered.resize(static_cast<size_t>(total));
        MPI_Gatherv(local.data(), static_cast<int>(localCount), MPI_DOUBLE,
                    rank == 0 ? gathered.data() : nullptr,
                    recvCounts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            std::vector<double> global(gridSize);
            for (int r = 0; r < nprocs; ++r) {
                size_t rox, roy, roz, rlx, rly, rlz;
                blockForRank(r, rox, roy, roz, rlx, rly, rlz);
                const size_t base = static_cast<size_t>(displs[r]);
                for (size_t k = 0; k < rlz; ++k) {
                    for (size_t j = 0; j < rly; ++j) {
                        for (size_t i = 0; i < rlx; ++i) {
                            const size_t lidx = base + (k * rly + j) * rlx + i;
                            const size_t gidx = idx3(rox + i, roy + j, roz + k, nx, ny);
                            global[gidx] = gathered[lidx];
                        }
                    }
                }
            }
            print_results(global, "Concentration");
        }
    }

    // Validation
    int exitCode = 0;
    if (validate) {
        if (rank == 0) printf("Validating result...\n");

        bool localNan = false;
        double localMin = 0.0;
        double localMax = 0.0;
        bool first = true;
        for (size_t k = 1; k <= lz; ++k) {
            for (size_t j = 1; j <= ly; ++j) {
                const size_t row = k * sz + j * sy;
                for (size_t i = 1; i <= lx; ++i) {
                    const double val = cold[row + i];
                    if (std::isnan(val) || std::isinf(val)) localNan = true;
                    if (first) {
                        localMin = localMax = val;
                        first = false;
                    } else {
                        localMin = std::min(localMin, val);
                        localMax = std::max(localMax, val);
                    }
                }
            }
        }

        int localNanInt = localNan ? 1 : 0;
        int globalNan = 0;
        double globalMin = 0.0;
        double globalMax = 0.0;
        MPI_Reduce(&localNanInt, &globalNan, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&localMin, &globalMin, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
        MPI_Reduce(&localMax, &globalMax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

        int valid = 1;
        if (rank == 0) {
            if (globalNan > 0) {
                printf("Validation failed: found NaN or Inf value\n");
                valid = 0;
            } else {
                printf("Concentration range: [%.6f, %.6f]\n", globalMin, globalMax);
                if (globalMax > 10.0 || globalMin < -10.0) {
                    printf("Validation failed: values out of expected range\n");
                    valid = 0;
                }
            }
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
            }
        }
        MPI_Bcast(&valid, 1, MPI_INT, 0, MPI_COMM_WORLD);
        exitCode = valid ? 0 : 1;
    }

    MPI_Type_free(&xMinSend);
    MPI_Type_free(&xMaxSend);
    MPI_Type_free(&xMinGhost);
    MPI_Type_free(&xMaxGhost);
    MPI_Type_free(&yMinSend);
    MPI_Type_free(&yMaxSend);
    MPI_Type_free(&yMinGhost);
    MPI_Type_free(&yMaxGhost);
    MPI_Type_free(&zMinSend);
    MPI_Type_free(&zMaxSend);
    MPI_Type_free(&zMinGhost);
    MPI_Type_free(&zMaxGhost);
    if (cart != MPI_COMM_WORLD) MPI_Comm_free(&cart);
    MPI_Finalize();
    return exitCode;
}
