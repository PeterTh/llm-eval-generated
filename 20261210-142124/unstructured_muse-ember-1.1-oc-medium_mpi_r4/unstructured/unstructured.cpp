#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include <mpi.h>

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

// Static connectivity information for each element (kept for reporting the
// memory footprint of the equivalent serial representation)
struct ElementStatic {
    idx_t material_idx;
    idx_t num_connections;
    idx_t connected_idx[MAX_CONNECTIONS];
    val_t connected_flux[MAX_CONNECTIONS];
};

struct ElementDynamic {
    val_t current_energy;
    val_t total_flux;
};

// Material type IDs
constexpr idx_t DEFAULT_MAT_ID = 0;
constexpr idx_t INFLOW_MAT_ID = 1;
constexpr idx_t OUTFLOW_MAT_ID = 2;

// ---------------------------------------------------------------------------
// MPI distributed-memory parallelisation
//
// The mesh is a 2-D N x N grid (idx = x*N + y, 4-neighbour stencil, Jacobi
// style update with double buffering).  Ranks are arranged in a 2-D process
// grid px x py (px*py = size, chosen as square as possible) and each rank
// owns one contiguous rectangular block of elements.  Only the owned block
// is stored (plus a one-cell halo of current_energy around it); the global
// mesh is never materialised redundantly on every rank.
//
// Per iteration:
//   * non-blocking halo exchange of neighbour-block boundary energies
//     (rows directly, columns via packing buffers) is posted,
//   * elements that do not touch a process boundary are updated while the
//     halo is in flight,
//   * after MPI_Waitall the boundary strip is updated using halo values.
// Communication is O(perimeter), computation O(area), so the scheme scales
// to large rank counts.  Neighbour visit order (+x,-x,+y,-y), the flux
// expression and the accumulation order are exactly those of the serial
// code, so results are bitwise identical for any rank count.
//
// Global reductions / result output are done in a way that preserves the
// serial semantics: the result hash is an XOR of per-element terms (hence
// order independent, combined with MPI_Reduce/MPI_BXOR), while validation
// and -r output gather the fields to rank 0 in global order and evaluate
// the original serial code on them.
// ---------------------------------------------------------------------------

struct BlockInfo {
    int px = 1, py = 1;      // process grid dimensions (x-dir, y-dir)
    int cx = 0, cy = 0;      // this rank's coordinates in the process grid
    int x0 = 0, y0 = 0;      // global origin of the owned block
    int rows = 0, cols = 0;  // owned block extent
};

static void blockRange(int coord, int p, int n, int& start, int& len) {
    const int base = n / p;
    const int rem = n % p;
    start = coord * base + std::min(coord, rem);
    len = base + (coord < rem ? 1 : 0);
}

// Choose px*py == size with px,py as close as possible (square subdomains
// minimise halo traffic on a square mesh); fall back to a strip for prime
// sizes.
static void chooseProcessGrid(int size, int& px, int& py) {
    px = 1;
    py = size;
    double best = std::numeric_limits<double>::max();
    for (int d = 1; 1LL * d * d <= size; ++d) {
        if (size % d != 0) continue;
        const int a = d, b = size / d;
        const double score = std::abs(std::log(static_cast<double>(a) / b));
        if (score < best) {
            best = score;
            px = a;
            py = b;
        }
    }
}

// Material id for a global element, replicating the serial corner assignment
// order exactly (matters for degenerate N==1).
inline idx_t materialIdFor(int gx, int gy, int n) {
    idx_t mat = DEFAULT_MAT_ID;
    if (gx == 0 && gy == 0) mat = INFLOW_MAT_ID;
    if (gx == 0 && gy == n - 1) mat = OUTFLOW_MAT_ID;
    if (gx == n - 1 && gy == 0) mat = OUTFLOW_MAT_ID;
    if (gx == n - 1 && gy == n - 1) mat = INFLOW_MAT_ID;
    return mat;
}

void runSimulation(MPI_Comm comm, const BlockInfo& bi,
                   const std::vector<Material>& materials,
                   std::vector<val_t>& curE, std::vector<val_t>& newE,
                   std::vector<val_t>& curF, std::vector<val_t>& newF,
                   const int n, const int n_iters) {
    const int rows = bi.rows, cols = bi.cols;
    const int W = cols + 2;  // padded row stride
    const int H = rows + 2;
    if (rows == 0 || cols == 0) return;  // empty block (more ranks than elems)

    const int rank_north = (bi.cx > 0) ? (bi.cx - 1) * bi.py + bi.cy : -1;
    const int rank_south = (bi.cx + 1 < bi.px) ? (bi.cx + 1) * bi.py + bi.cy : -1;
    const int rank_west  = (bi.cy > 0) ? bi.cx * bi.py + (bi.cy - 1) : -1;
    const int rank_east  = (bi.cy + 1 < bi.py) ? bi.cx * bi.py + (bi.cy + 1) : -1;

    const bool has_north = rank_north >= 0 && bi.x0 > 0;
    const bool has_south = rank_south >= 0 && bi.x0 + rows < n;
    const bool has_west  = rank_west >= 0 && bi.y0 > 0;
    const bool has_east  = rank_east >= 0 && bi.y0 + cols < n;

    // Tags: 0 = sent toward -x, 1 = sent toward +x, 2 = toward -y, 3 = +y.
    std::vector<val_t> send_west(rows), send_east(rows);
    std::vector<val_t> recv_west(rows), recv_east(rows);

    const val_t default_coeff = materials[DEFAULT_MAT_ID].transfer_coeff;

    for (int iter = 0; iter < n_iters; ++iter) {
        val_t* __restrict__ cE = curE.data();
        val_t* __restrict__ nE = newE.data();
        val_t* __restrict__ cF = curF.data();
        val_t* __restrict__ nF = newF.data();

        MPI_Request reqs[8];
        int nreq = 0;

        // Post halo receives (north/south rows are contiguous in the padded
        // array; west/east columns go through packing buffers).
        if (has_north)
            MPI_Irecv(cE + 1, cols, MPI_DOUBLE, rank_north, 1, comm, &reqs[nreq++]);
        if (has_south)
            MPI_Irecv(cE + (H - 1) * W + 1, cols, MPI_DOUBLE, rank_south, 0, comm, &reqs[nreq++]);
        if (has_west)
            MPI_Irecv(recv_west.data(), rows, MPI_DOUBLE, rank_west, 3, comm, &reqs[nreq++]);
        if (has_east)
            MPI_Irecv(recv_east.data(), rows, MPI_DOUBLE, rank_east, 2, comm, &reqs[nreq++]);

        // Pack and post halo sends.
        if (has_north)
            MPI_Isend(cE + 1 * W + 1, cols, MPI_DOUBLE, rank_north, 0, comm, &reqs[nreq++]);
        if (has_south)
            MPI_Isend(cE + rows * W + 1, cols, MPI_DOUBLE, rank_south, 1, comm, &reqs[nreq++]);
        if (has_west || has_east) {
            for (int lx = 0; lx < rows; ++lx) {
                const int base = (lx + 1) * W;
                if (has_west) send_west[lx] = cE[base + 1];
                if (has_east) send_east[lx] = cE[base + cols];
            }
        }
        if (has_west)
            MPI_Isend(send_west.data(), rows, MPI_DOUBLE, rank_west, 2, comm, &reqs[nreq++]);
        if (has_east)
            MPI_Isend(send_east.data(), rows, MPI_DOUBLE, rank_east, 3, comm, &reqs[nreq++]);

        // Interior update (does not need halo data): all four neighbours are
        // owned, external flow is the default material's (0), and the flux
        // expression/order matches computeFlux() in the serial code.
        for (int lx = 1; lx < rows - 1; ++lx) {
            const int base = (lx + 1) * W;
            val_t* __restrict__ pE = nE + base;
            const val_t* __restrict__ pC = cE + base;
            val_t* __restrict__ pF = nF + base;
            const val_t* __restrict__ pCF = cF + base;
            const int up = base - W, dn = base + W;
            for (int ly = 1; ly < cols - 1; ++ly) {
                const int j = ly + 1;
                const val_t c = pC[j];
                val_t total_flux = 0.0;
                total_flux += (cE[dn + j] - c) * default_coeff * 1.0 * 0.25;
                total_flux += (cE[up + j] - c) * default_coeff * 1.0 * 0.25;
                total_flux += (pC[j + 1] - c) * default_coeff * 1.0 * 0.25;
                total_flux += (pC[j - 1] - c) * default_coeff * 1.0 * 0.25;
                pE[j] = c + total_flux;
                pF[j] = pCF[j] + std::abs(total_flux);
            }
        }

        if (nreq > 0) MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);

        // Scatter received west/east columns into the halo.
        if (has_west)
            for (int lx = 0; lx < rows; ++lx) cE[(lx + 1) * W + 0] = recv_west[lx];
        if (has_east)
            for (int lx = 0; lx < rows; ++lx) cE[(lx + 1) * W + (W - 1)] = recv_east[lx];

        // Boundary strip update: neighbours are owned or halo values; out of
        // global bounds neighbours are skipped, exactly as serially.
        for (int lx = 0; lx < rows; ++lx) {
            const bool interior_row = (lx >= 1 && lx < rows - 1);
            const int gx = bi.x0 + lx;
            const int base = (lx + 1) * W;
            for (int ly = 0; ly < cols; ++ly) {
                if (interior_row && ly >= 1 && ly < cols - 1) continue;
                const int gy = bi.y0 + ly;
                const int j = ly + 1;
                const val_t c = cE[base + j];
                const Material& mat = materials[materialIdFor(gx, gy, n)];
                val_t total_flux = mat.external_flow;
                if (gx + 1 < n)
                    total_flux += (cE[base + W + j] - c) * mat.transfer_coeff * 1.0 * 0.25;
                if (gx > 0)
                    total_flux += (cE[base - W + j] - c) * mat.transfer_coeff * 1.0 * 0.25;
                if (gy + 1 < n)
                    total_flux += (cE[base + j + 1] - c) * mat.transfer_coeff * 1.0 * 0.25;
                if (gy > 0)
                    total_flux += (cE[base + j - 1] - c) * mat.transfer_coeff * 1.0 * 0.25;
                nE[base + j] = c + total_flux;
                nF[base + j] = cF[base + j] + std::abs(total_flux);
            }
        }

        curE.swap(newE);
        curF.swap(newF);
    }
}

// Validate simulation results (serial semantics, on rank 0's gathered data)
bool validateResults(const std::vector<val_t>& energies,
                     const std::vector<val_t>& fluxes) {
    val_t energy_sum = 0.0;
    val_t flux_sum = 0.0;
    val_t energy_max = std::numeric_limits<val_t>::lowest();
    val_t energy_min = std::numeric_limits<val_t>::max();

    for (size_t i = 0; i < energies.size(); ++i) {
        energy_sum += energies[i];
        flux_sum += fluxes[i];
        energy_max = std::max(energies[i], energy_max);
        energy_min = std::min(energies[i], energy_min);
    }

    printf("Validation results:\n");
    printf("  Energy sum: %.12f\n", energy_sum);
    printf("  Flux sum: %.2f\n", flux_sum);
    printf("  Energy range: [%.6f, %.6f]\n", energy_min, energy_max);

    constexpr val_t energy_epsilon = 1e-8;

    if (!std::isfinite(energy_sum)) {
        printf("  ERROR: Energy sum is not finite\n");
        return false;
    }

    if (std::abs(energy_sum) > energy_epsilon) {
        printf("  WARNING: Energy sum diverged from 0 (expected conservation)\n");
    }

    if (!std::isfinite(flux_sum)) {
        printf("  ERROR: Flux sum is not finite\n");
        return false;
    }

    if (!std::isfinite(energy_max) || !std::isfinite(energy_min)) {
        printf("  ERROR: Energy extrema are not finite\n");
        return false;
    }

    printf("  Validation: PASSED\n");
    return true;
}

// Global hash: XOR of the serial per-element terms (order independent).
uint64_t computeLocalHash(const BlockInfo& bi, const std::vector<val_t>& curE,
                          const std::vector<val_t>& curF, const int n) {
    const int W = bi.cols + 2;
    uint64_t hashBits = 0;
    for (int lx = 0; lx < bi.rows; ++lx) {
        const int gx = bi.x0 + lx;
        for (int ly = 0; ly < bi.cols; ++ly) {
            const int gy = bi.y0 + ly;
            const size_t i = static_cast<size_t>(gx) * n + gy;
            const size_t j = static_cast<size_t>(lx + 1) * W + (ly + 1);
            const uint64_t* e_ptr = reinterpret_cast<const uint64_t*>(&curE[j]);
            const uint64_t* f_ptr = reinterpret_cast<const uint64_t*>(&curF[j]);
            hashBits ^= (*e_ptr + i) * 0x9e3779b97f4a7c15ULL;
            hashBits ^= (*f_ptr + i) * 0xbf58476d1ce4e5b9ULL;
        }
    }
    return hashBits;
}

// Gather owned (energy,flux) blocks to rank 0 in global order.
void gatherGlobal(MPI_Comm comm, const BlockInfo& bi, int size,
                  const std::vector<val_t>& curE, const std::vector<val_t>& curF,
                  const int n, bool wantFlux,
                  std::vector<val_t>& globalE, std::vector<val_t>& globalF) {
    const int rank = bi.cx * bi.py + bi.cy;
    const int W = bi.cols + 2;

    std::vector<val_t> localE(static_cast<size_t>(bi.rows) * bi.cols);
    std::vector<val_t> localF(wantFlux ? static_cast<size_t>(bi.rows) * bi.cols : 0);
    for (int lx = 0; lx < bi.rows; ++lx) {
        const val_t* srcE = &curE[static_cast<size_t>(lx + 1) * W + 1];
        std::copy(srcE, srcE + bi.cols, &localE[static_cast<size_t>(lx) * bi.cols]);
        if (wantFlux) {
            const val_t* srcF = &curF[static_cast<size_t>(lx + 1) * W + 1];
            std::copy(srcF, srcF + bi.cols, &localF[static_cast<size_t>(lx) * bi.cols]);
        }
    }

    std::vector<int> counts(size), displs(size);
    // Rank r has coordinates (r/py, r%py); block sizes follow the same rule.
    for (int r = 0; r < size; ++r) {
        const int cx = r / bi.py, cy = r % bi.py;
        int xs, rs, ys, cs;
        blockRange(cx, bi.px, n, xs, rs);
        blockRange(cy, bi.py, n, ys, cs);
        counts[r] = rs * cs;
        displs[r] = (r == 0) ? 0 : displs[r - 1] + counts[r - 1];
    }

    std::vector<val_t> gatheredE, gatheredF;
    if (rank == 0) {
        gatheredE.resize(static_cast<size_t>(n) * n);
        if (wantFlux) gatheredF.resize(static_cast<size_t>(n) * n);
    }
    MPI_Gatherv(localE.data(), static_cast<int>(localE.size()), MPI_DOUBLE,
                rank == 0 ? gatheredE.data() : nullptr, counts.data(), displs.data(),
                MPI_DOUBLE, 0, comm);
    if (wantFlux)
        MPI_Gatherv(localF.data(), static_cast<int>(localF.size()), MPI_DOUBLE,
                    rank == 0 ? gatheredF.data() : nullptr, counts.data(), displs.data(),
                    MPI_DOUBLE, 0, comm);

    if (rank != 0) return;
    globalE.assign(static_cast<size_t>(n) * n, 0.0);
    if (wantFlux) globalF.assign(static_cast<size_t>(n) * n, 0.0);
    for (int r = 0; r < size; ++r) {
        const int cx = r / bi.py, cy = r % bi.py;
        int xs, rs, ys, cs;
        blockRange(cx, bi.px, n, xs, rs);
        blockRange(cy, bi.py, n, ys, cs);
        const val_t* srcE = &gatheredE[displs[r]];
        for (int lx = 0; lx < rs; ++lx) {
            val_t* dstE = &globalE[static_cast<size_t>(xs + lx) * n + ys];
            std::copy(srcE + static_cast<size_t>(lx) * cs,
                      srcE + static_cast<size_t>(lx + 1) * cs, dstE);
        }
        if (wantFlux) {
            const val_t* srcF = &gatheredF[displs[r]];
            for (int lx = 0; lx < rs; ++lx) {
                val_t* dstF = &globalF[static_cast<size_t>(xs + lx) * n + ys];
                std::copy(srcF + static_cast<size_t>(lx) * cs,
                          srcF + static_cast<size_t>(lx + 1) * cs, dstF);
            }
        }
    }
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
    MPI_Comm comm = MPI_COMM_WORLD;
    int rank = 0, size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    int n_elems_root = 512;
    int n_iters = 10;
    bool validate = false;
    bool printResults = false;
    const char* badOption = nullptr;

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
            if (rank == 0) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            badOption = argv[i];
        }
    }
    if (badOption) {
        if (rank == 0) {
            printf("Unknown option: %s\n", badOption);
            printUsage(argv[0]);
        }
        MPI_Finalize();
        return 1;
    }
    if (n_elems_root < 1) n_elems_root = 1;
    if (n_iters < 0) n_iters = 0;

    const int n = n_elems_root;
    const size_t n_elems = static_cast<size_t>(n) * n;

    BlockInfo bi;
    chooseProcessGrid(size, bi.px, bi.py);
    bi.cx = rank / bi.py;
    bi.cy = rank % bi.py;
    blockRange(bi.cx, bi.px, n, bi.x0, bi.rows);
    blockRange(bi.cy, bi.py, n, bi.y0, bi.cols);

    if (rank == 0) {
        printf("Unstructured Mesh Energy Transfer Benchmark\n");
        printf("============================================\n");
        printf("Grid size: %d x %d = %zu elements\n", n, n, n_elems);
        printf("Iterations: %d\n", n_iters);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("MPI ranks: %d (%dx%d process grid)\n", size, bi.px, bi.py);
        printf("\n");

        printf("Building unstructured mesh...\n");
        const size_t static_mem = n_elems * sizeof(ElementStatic);
        const size_t dynamic_mem = n_elems * sizeof(ElementDynamic) * 2;
        const size_t total_mem = static_mem + dynamic_mem;
        printf("Memory usage: %.2f MB (static: %.2f MB, dynamic: %.2f MB)\n",
               total_mem / (1024.0 * 1024.0),
               static_mem / (1024.0 * 1024.0),
               dynamic_mem / (1024.0 * 1024.0));
        printf("\n");
        printf("Running simulation...\n");
        fflush(stdout);
    }

    std::vector<Material> materials;
    materials.emplace_back(Material{0.8, 0.0});
    materials.emplace_back(Material{0.8, 0.5});
    materials.emplace_back(Material{0.8, -0.5});

    const int W = bi.cols + 2, H = bi.rows + 2;
    std::vector<val_t> curE(static_cast<size_t>(H) * W, 0.0);
    std::vector<val_t> newE(static_cast<size_t>(H) * W, 0.0);
    std::vector<val_t> curF(static_cast<size_t>(H) * W, 0.0);
    std::vector<val_t> newF(static_cast<size_t>(H) * W, 0.0);

    MPI_Barrier(comm);
    const double t_start = MPI_Wtime();
    runSimulation(comm, bi, materials, curE, newE, curF, newF, n, n_iters);
    MPI_Barrier(comm);
    const double t_end = MPI_Wtime();

    double elapsed = t_end - t_start;
    double elapsed_max = elapsed;
    MPI_Reduce(&elapsed, &elapsed_max, 1, MPI_DOUBLE, MPI_MAX, 0, comm);

    uint64_t localHash = computeLocalHash(bi, curE, curF, n);
    uint64_t globalHash = 0;
    MPI_Reduce(&localHash, &globalHash, 1, MPI_UINT64_T, MPI_BXOR, 0, comm);

    if (rank == 0) {
        const long duration_ms = static_cast<long>(elapsed_max * 1000.0);
        printf("Computation time: %ld ms\n", duration_ms);

        const int n_measured_iters = std::max(n_iters - 1, 1);
        const double time_per_iter = elapsed_max * 1000.0 / n_measured_iters;
        const double secs = elapsed_max > 0 ? elapsed_max : 1e-9;
        const double giga_elems_per_sec =
            (static_cast<double>(n_measured_iters) * static_cast<double>(n_elems)) / secs / 1e9;
        const double gflops = giga_elems_per_sec * 22.0;

        printf("Performance:\n");
        printf("  Time per iteration: %.4f ms\n", time_per_iter);
        printf("  Elements/sec: %.4f GigaElements/s\n", giga_elems_per_sec);
        printf("  Performance: %.4f GFLOPS\n", gflops);
        printf("  Result hash: %016lX\n", globalHash);
        printf("\n");
        fflush(stdout);
    }

    if (printResults || validate) {
        std::vector<val_t> globalE, globalF;
        gatherGlobal(comm, bi, size, curE, curF, n, validate, globalE, globalF);
        if (rank == 0) {
            if (printResults) print_results(globalE, "ElementEnergy");
            if (validate) {
                if (!validateResults(globalE, globalF)) {
                    MPI_Finalize();
                    return 1;
                }
            }
        }
    }

    MPI_Finalize();
    return 0;
}
