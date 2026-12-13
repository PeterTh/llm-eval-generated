#include <algorithm>
#include <chrono>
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

// Static connectivity information for each element (kept for size reporting)
struct ElementStatic {
    idx_t material_idx;
    idx_t num_connections;
    idx_t connected_idx[MAX_CONNECTIONS];     // Indices of connected elements
    val_t connected_flux[MAX_CONNECTIONS];    // Flux coefficients for each connection
};

// Dynamic state for each element
struct ElementDynamic {
    val_t current_energy;
    val_t total_flux;
};

// Material type IDs
constexpr idx_t DEFAULT_MAT_ID = 0;
constexpr idx_t INFLOW_MAT_ID = 1;
constexpr idx_t OUTFLOW_MAT_ID = 2;

// ---------------------------------------------------------------------------
// Distributed state: each rank owns a rectangular tile of the global
// N x N grid (an unstructured mesh in the original code, here a 2D Cartesian
// MPI decomposition).  Energies are stored in a padded local array with a
// one-cell ghost layer on every tile edge, so neighbours owned by other
// ranks are reached exactly like local neighbours once the halo exchange
// for the iteration has completed.  Connection lists are pre-resolved to
// padded local indices, removing all global->local translation and special
// boundary branching from the inner loop.
// ---------------------------------------------------------------------------
struct LocalElem {
    int nbr[MAX_CONNECTIONS];       // padded indices into the energy array
    val_t flux[MAX_CONNECTIONS];    // per-connection flux coefficients
    val_t coeff;                    // material transfer coefficient
    val_t ext_flow;                 // material external flow
    int nconn;
};

struct DistributedWorld {
    MPI_Comm cart = MPI_COMM_NULL;
    int rank = 0;
    int size = 1;
    int dims[2] = {1, 1};
    int coords[2] = {0, 0};
    int nbr_rank[4] = {MPI_PROC_NULL, MPI_PROC_NULL, MPI_PROC_NULL, MPI_PROC_NULL};
    // nbr_rank: 0=up(-x), 1=down(+x), 2=left(-y), 3=right(+y)

    int n_root = 0;                 // global grid is n_root x n_root
    int x0 = 0, y0 = 0;             // global origin of this tile
    int lh = 0, lw = 0;             // local tile height / width
    int wp = 0;                     // padded width (lw + 2)
    size_t local_n = 0;

    std::vector<LocalElem> elems;            // static data, local elements
    std::vector<val_t> energy_cur;           // padded (lh+2) x (lw+2)
    std::vector<val_t> energy_nxt;           // padded
    std::vector<val_t> flux_cur;             // local_n, compact
    std::vector<val_t> flux_nxt;             // local_n, compact

    // packed column halo buffers
    std::vector<val_t> send_left, recv_left, send_right, recv_right;
};

// Range [start, start+len) of partition `idx` of `n` into `parts` parts.
inline void partition_range(int n, int parts, int idx, int& start, int& len) {
    const int base = n / parts;
    const int rem = n % parts;
    len = base + (idx < rem ? 1 : 0);
    start = idx * base + std::min(idx, rem);
}

// Choose a 2D Cartesian process grid px*py == size minimising tile perimeter
// (hence halo volume), preferring square-ish tiles on ties.
inline void choose_dims(int size, int n_root, int dims[2]) {
    int best_px = 1, best_py = size;
    double best_score = std::numeric_limits<double>::max();
    double best_aspect = std::numeric_limits<double>::max();
    bool found = false;
    for (int px = 1; px <= size; ++px) {
        if (size % px != 0) continue;
        const int py = size / px;
        if (px > n_root || py > n_root) continue;  // avoid empty tiles if possible
        const double th = static_cast<double>((n_root + px - 1) / px);
        const double tw = static_cast<double>((n_root + py - 1) / py);
        const double perim = 2.0 * (th + tw);
        const double aspect = std::abs(th - tw);
        if (!found || perim < best_score - 1e-12 ||
            (std::abs(perim - best_score) <= 1e-12 && aspect < best_aspect)) {
            best_score = perim;
            best_aspect = aspect;
            best_px = px;
            best_py = py;
            found = true;
        }
    }
    if (!found) {  // more ranks than elements: fall back to a strip
        best_px = 1;
        best_py = size;
    }
    dims[0] = best_px;
    dims[1] = best_py;
}

// Build the local tile of the 2D square grid (same materials, corner
// inflow/outflow assignment and connection order as the sequential code).
void buildSquare2DLocal(DistributedWorld& w, int n_elems_root, MPI_Comm cart) {
    w.cart = cart;
    MPI_Comm_rank(cart, &w.rank);
    MPI_Comm_size(cart, &w.size);
    int periods_out[2] = {0, 0};
    MPI_Cart_get(cart, 2, w.dims, periods_out, w.coords);
    w.n_root = n_elems_root;

    // Neighbour ranks via Cartesian shifts (MPI_PROC_NULL at global edges).
    int src = MPI_PROC_NULL, dst = MPI_PROC_NULL;
    MPI_Cart_shift(cart, 0, 1, &src, &dst);
    w.nbr_rank[0] = src;  // up:   receives from coord-1
    w.nbr_rank[1] = dst;  // down: sends to coord+1
    MPI_Cart_shift(cart, 1, 1, &src, &dst);
    w.nbr_rank[2] = src;  // left: receives from coord-1
    w.nbr_rank[3] = dst;  // right: sends to coord+1

    partition_range(n_elems_root, w.dims[0], w.coords[0], w.x0, w.lh);
    partition_range(n_elems_root, w.dims[1], w.coords[1], w.y0, w.lw);
    w.wp = w.lw + 2;
    w.local_n = static_cast<size_t>(w.lh) * static_cast<size_t>(w.lw);

    const Material materials[3] = {{0.8, 0.0}, {0.8, 0.5}, {0.8, -0.5}};
    const int last = n_elems_root - 1;

    w.elems.assign(w.local_n, LocalElem{});
    const size_t padded_n = static_cast<size_t>(w.lh + 2) * static_cast<size_t>(w.wp);
    w.energy_cur.assign(padded_n, 0.0);
    w.energy_nxt.assign(padded_n, 0.0);
    w.flux_cur.assign(w.local_n, 0.0);
    w.flux_nxt.assign(w.local_n, 0.0);
    w.send_left.assign(w.lh, 0.0);
    w.recv_left.assign(w.lh, 0.0);
    w.send_right.assign(w.lh, 0.0);
    w.recv_right.assign(w.lh, 0.0);

    const int offsets[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    for (int lx = 0; lx < w.lh; ++lx) {
        for (int ly = 0; ly < w.lw; ++ly) {
            const int x = w.x0 + lx;
            const int y = w.y0 + ly;
            LocalElem& elem = w.elems[static_cast<size_t>(lx) * w.lw + ly];

            idx_t mat_id = DEFAULT_MAT_ID;
            if ((x == 0 && y == 0) || (x == last && y == last)) {
                mat_id = INFLOW_MAT_ID;
            } else if ((x == 0 && y == last) || (x == last && y == 0)) {
                mat_id = OUTFLOW_MAT_ID;
            }
            elem.coeff = materials[mat_id].transfer_coeff;
            elem.ext_flow = materials[mat_id].external_flow;
            elem.nconn = 0;

            for (int n = 0; n < 4; ++n) {
                const int nx = x + offsets[n][0];
                const int ny = y + offsets[n][1];
                if (nx >= 0 && nx < n_elems_root && ny >= 0 && ny < n_elems_root) {
                    const int nlx = nx - w.x0;  // -1..lh, i.e. may be a ghost cell
                    const int nly = ny - w.y0;  // -1..lw
                    elem.nbr[elem.nconn] = (nlx + 1) * w.wp + (nly + 1);
                    elem.flux[elem.nconn] = 1.0;
                    ++elem.nconn;
                }
            }
        }
    }
}

// One element update; arithmetic/order identical to the sequential kernel.
inline void computeElem(DistributedWorld& w, size_t li, int pi) {
    const LocalElem& e = w.elems[li];
    const val_t cur = w.energy_cur[pi];
    val_t total_flux = e.ext_flow;
    for (int j = 0; j < e.nconn; ++j) {
        const val_t other = w.energy_cur[e.nbr[j]];
        total_flux += (other - cur) * e.coeff * e.flux[j] * 0.25;
    }
    w.energy_nxt[pi] = cur + total_flux;
    w.flux_nxt[li] = w.flux_cur[li] + std::abs(total_flux);
}

// Run simulation for n_iters iterations with halo exchange per iteration.
// Interior elements (not touching a tile edge) are computed while the
// non-blocking halo exchange is in flight; boundary elements follow.
void runSimulation(DistributedWorld& w, const int n_iters) {
    const int lh = w.lh, lw = w.lw, wp = w.wp;
    constexpr int TAG_ROW = 0, TAG_COL = 1;

    for (int iter = 0; iter < n_iters; ++iter) {
        MPI_Request req[8];
        int nreq = 0;
        const bool has_up = w.nbr_rank[0] != MPI_PROC_NULL && lw > 0;
        const bool has_down = w.nbr_rank[1] != MPI_PROC_NULL && lw > 0;
        const bool has_left = w.nbr_rank[2] != MPI_PROC_NULL && lh > 0;
        const bool has_right = w.nbr_rank[3] != MPI_PROC_NULL && lh > 0;

        // Post receives into ghost rows (contiguous) and packed column buffers.
        if (has_up) {
            MPI_Irecv(&w.energy_cur[1], lw, MPI_DOUBLE, w.nbr_rank[0], TAG_ROW, w.cart, &req[nreq++]);
        }
        if (has_down) {
            MPI_Irecv(&w.energy_cur[(lh + 1) * wp + 1], lw, MPI_DOUBLE, w.nbr_rank[1], TAG_ROW, w.cart, &req[nreq++]);
        }
        if (has_left) {
            MPI_Irecv(w.recv_left.data(), lh, MPI_DOUBLE, w.nbr_rank[2], TAG_COL, w.cart, &req[nreq++]);
        }
        if (has_right) {
            MPI_Irecv(w.recv_right.data(), lh, MPI_DOUBLE, w.nbr_rank[3], TAG_COL, w.cart, &req[nreq++]);
        }
        // Post sends: edge rows directly, edge columns from packed buffers.
        if (has_up) {
            MPI_Isend(&w.energy_cur[wp + 1], lw, MPI_DOUBLE, w.nbr_rank[0], TAG_ROW, w.cart, &req[nreq++]);
        }
        if (has_down) {
            MPI_Isend(&w.energy_cur[lh * wp + 1], lw, MPI_DOUBLE, w.nbr_rank[1], TAG_ROW, w.cart, &req[nreq++]);
        }
        if (has_left) {
            for (int r = 0; r < lh; ++r) w.send_left[r] = w.energy_cur[(r + 1) * wp + 1];
            MPI_Isend(w.send_left.data(), lh, MPI_DOUBLE, w.nbr_rank[2], TAG_COL, w.cart, &req[nreq++]);
        }
        if (has_right) {
            for (int r = 0; r < lh; ++r) w.send_right[r] = w.energy_cur[(r + 1) * wp + lw];
            MPI_Isend(w.send_right.data(), lh, MPI_DOUBLE, w.nbr_rank[3], TAG_COL, w.cart, &req[nreq++]);
        }

        // Interior: all neighbours are local, safe to compute during exchange.
        for (int lx = 1; lx < lh - 1; ++lx) {
            const int row_pad = (lx + 1) * wp;
            const size_t row_loc = static_cast<size_t>(lx) * lw;
            for (int ly = 1; ly < lw - 1; ++ly) {
                computeElem(w, row_loc + ly, row_pad + ly + 1);
            }
        }

        if (nreq > 0) MPI_Waitall(nreq, req, MPI_STATUSES_IGNORE);

        // Scatter received column packs into the ghost columns.
        if (has_left) {
            for (int r = 0; r < lh; ++r) w.energy_cur[(r + 1) * wp] = w.recv_left[r];
        }
        if (has_right) {
            for (int r = 0; r < lh; ++r) w.energy_cur[(r + 1) * wp + lw + 1] = w.recv_right[r];
        }

        // Boundary elements: first/last local row or column.
        for (int lx = 0; lx < lh; ++lx) {
            const bool edge_row = (lx == 0 || lx == lh - 1);
            const int row_pad = (lx + 1) * wp;
            const size_t row_loc = static_cast<size_t>(lx) * lw;
            for (int ly = 0; ly < lw; ++ly) {
                if (!edge_row && ly != 0 && ly != lw - 1) continue;  // already done
                computeElem(w, row_loc + ly, row_pad + ly + 1);
            }
        }

        w.energy_cur.swap(w.energy_nxt);
        w.flux_cur.swap(w.flux_nxt);
    }
}

// Global validation via reductions; only the root prints. Returns validity.
bool validateResults(const DistributedWorld& w, bool& valid_out) {
    val_t energy_sum = 0.0, flux_sum = 0.0;
    val_t energy_max = std::numeric_limits<val_t>::lowest();
    val_t energy_min = std::numeric_limits<val_t>::max();
    for (size_t i = 0; i < w.local_n; ++i) {
        const val_t e = w.energy_cur[(static_cast<int>(i) / std::max(w.lw, 1) + 1) * w.wp +
                                     (static_cast<int>(i) % std::max(w.lw, 1) + 1)];
        energy_sum += e;
        flux_sum += w.flux_cur[i];
        energy_max = std::max(e, energy_max);
        energy_min = std::min(e, energy_min);
    }

    val_t g_sum = 0.0, g_flux = 0.0, g_max = 0.0, g_min = 0.0;
    MPI_Reduce(&energy_sum, &g_sum, 1, MPI_DOUBLE, MPI_SUM, 0, w.cart);
    MPI_Reduce(&flux_sum, &g_flux, 1, MPI_DOUBLE, MPI_SUM, 0, w.cart);
    MPI_Reduce(&energy_max, &g_max, 1, MPI_DOUBLE, MPI_MAX, 0, w.cart);
    MPI_Reduce(&energy_min, &g_min, 1, MPI_DOUBLE, MPI_MIN, 0, w.cart);

    valid_out = true;
    if (w.rank == 0) {
        printf("Validation results:\n");
        printf("  Energy sum: %.12f\n", g_sum);
        printf("  Flux sum: %.2f\n", g_flux);
        printf("  Energy range: [%.6f, %.6f]\n", g_min, g_max);

        constexpr val_t energy_epsilon = 1e-8;
        if (!std::isfinite(g_sum)) {
            printf("  ERROR: Energy sum is not finite\n");
            valid_out = false;
        }
        if (std::abs(g_sum) > energy_epsilon) {
            printf("  WARNING: Energy sum diverged from 0 (expected conservation)\n");
        }
        if (!std::isfinite(g_flux)) {
            printf("  ERROR: Flux sum is not finite\n");
            valid_out = false;
        }
        if (!std::isfinite(g_max) || !std::isfinite(g_min)) {
            printf("  ERROR: Energy extrema are not finite\n");
            valid_out = false;
        }
        if (valid_out) printf("  Validation: PASSED\n");
    }
    MPI_Bcast(&valid_out, 1, MPI_C_BOOL, 0, w.cart);
    return valid_out;
}

// Global hash: XOR of per-element terms is order-independent, so XOR-ing the
// per-rank partial XORs reproduces the sequential hash exactly.
uint64_t computeGlobalHash(const DistributedWorld& w) {
    uint64_t hash = 0;
    for (int lx = 0; lx < w.lh; ++lx) {
        for (int ly = 0; ly < w.lw; ++ly) {
            const size_t gi = static_cast<size_t>(w.x0 + lx) * w.n_root + (w.y0 + ly);
            const size_t li = static_cast<size_t>(lx) * w.lw + ly;
            const int pi = (lx + 1) * w.wp + (ly + 1);
            const uint64_t* e_ptr = reinterpret_cast<const uint64_t*>(&w.energy_cur[pi]);
            const uint64_t* f_ptr = reinterpret_cast<const uint64_t*>(&w.flux_cur[li]);
            hash ^= (*e_ptr + gi) * 0x9e3779b97f4a7c15ULL;
            hash ^= (*f_ptr + gi) * 0xbf58476d1ce4e5b9ULL;
        }
    }
    unsigned long long partial = static_cast<unsigned long long>(hash);
    std::vector<unsigned long long> parts;
    if (w.rank == 0) parts.assign(w.size, 0);
    MPI_Gather(&partial, 1, MPI_UNSIGNED_LONG_LONG,
               w.rank == 0 ? parts.data() : nullptr, 1, MPI_UNSIGNED_LONG_LONG, 0, w.cart);
    if (w.rank != 0) return 0;
    uint64_t out = 0;
    for (auto p : parts) out ^= static_cast<uint64_t>(p);
    return out;
}

// Assemble the global energy vector (global order) on the root by receiving
// each tile row-by-row. Only used when results are requested.
void gatherGlobalEnergies(const DistributedWorld& w, std::vector<double>& global) {
    global.assign(static_cast<size_t>(w.n_root) * w.n_root, 0.0);
    const int wp = w.wp;
    if (w.rank != 0) {
        for (int lx = 0; lx < w.lh; ++lx) {
            MPI_Send(const_cast<val_t*>(&w.energy_cur[(lx + 1) * wp + 1]), w.lw,
                     MPI_DOUBLE, 0, 777, w.cart);
        }
        return;
    }
    // Root: iterate tiles in Cartesian order, matching the senders' order.
    for (int cx = 0; cx < w.dims[0]; ++cx) {
        for (int cy = 0; cy < w.dims[1]; ++cy) {
            int trank = 0;
            const int tc[2] = {cx, cy};
            MPI_Cart_rank(w.cart, tc, &trank);
            int tx0 = 0, ty0 = 0, tlh = 0, tlw = 0;
            partition_range(w.n_root, w.dims[0], cx, tx0, tlh);
            partition_range(w.n_root, w.dims[1], cy, ty0, tlw);
            if (tlh == 0 || tlw == 0) continue;
            for (int lx = 0; lx < tlh; ++lx) {
                double* dst = &global[static_cast<size_t>(tx0 + lx) * w.n_root + ty0];
                if (trank == 0) {
                    const DistributedWorld& self = w;
                    for (int ly = 0; ly < tlw; ++ly) dst[ly] = self.energy_cur[(lx + 1) * wp + 1 + ly];
                } else {
                    MPI_Recv(dst, tlw, MPI_DOUBLE, trank, 777, w.cart, MPI_STATUS_IGNORE);
                }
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

    int world_rank = 0, world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    const bool is_root = (world_rank == 0);

    int n_elems_root = 512;
    int n_iters = 10;
    bool validate = false;
    bool printResults = false;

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
            if (is_root) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (is_root) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }
    if (n_elems_root <= 0) n_elems_root = 512;

    const int n_elems = n_elems_root * n_elems_root;

    if (is_root) {
        printf("Unstructured Mesh Energy Transfer Benchmark\n");
        printf("============================================\n");
        printf("Grid size: %d x %d = %d elements\n", n_elems_root, n_elems_root, n_elems);
        printf("Iterations: %d\n", n_iters);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("\n");
        printf("Building unstructured mesh...\n");
    }

    // 2D Cartesian decomposition (periods off: no wrap-around neighbours).
    int dims[2];
    choose_dims(world_size, n_elems_root, dims);
    const int periods[2] = {0, 0};
    MPI_Comm cart = MPI_COMM_NULL;
    // reorder=0 keeps cart rank == world rank, so rank 0 is the output root.
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart);

    DistributedWorld world;
    buildSquare2DLocal(world, n_elems_root, cart);

    if (is_root) {
        const size_t static_mem = static_cast<size_t>(n_elems) * sizeof(ElementStatic);
        const size_t dynamic_mem = static_cast<size_t>(n_elems) * sizeof(ElementDynamic) * 2;
        const size_t total_mem = static_mem + dynamic_mem;
        printf("Memory usage: %.2f MB (static: %.2f MB, dynamic: %.2f MB)\n",
               total_mem / (1024.0 * 1024.0),
               static_mem / (1024.0 * 1024.0),
               dynamic_mem / (1024.0 * 1024.0));
        printf("\n");
        printf("Running simulation...\n");
    }

    MPI_Barrier(cart);
    const double start = MPI_Wtime();
    runSimulation(world, n_iters);
    MPI_Barrier(cart);
    const double end = MPI_Wtime();
    const double local_seconds = end - start;
    double max_seconds = 0.0;
    MPI_Reduce(&local_seconds, &max_seconds, 1, MPI_DOUBLE, MPI_MAX, 0, cart);

    int exit_code = 0;
    if (is_root) {
        const long duration_ms = static_cast<long>(max_seconds * 1000.0);
        printf("Computation time: %ld ms\n", duration_ms);

        const int n_measured_iters = std::max(n_iters - 1, 1);
        const double time_per_iter = static_cast<double>(duration_ms) / n_measured_iters;
        const double giga_elems_per_sec =
            (n_measured_iters * static_cast<double>(n_elems)) / (duration_ms / 1000.0) / 1e9;
        const double gflops = giga_elems_per_sec * 22.0;

        printf("Performance:\n");
        printf("  Time per iteration: %.4f ms\n", time_per_iter);
        printf("  Elements/sec: %.4f GigaElements/s\n", giga_elems_per_sec);
        printf("  Performance: %.4f GFLOPS\n", gflops);
    }

    const uint64_t hash = computeGlobalHash(world);
    if (is_root) {
        printf("  Result hash: %016lX\n", static_cast<unsigned long>(hash));
        printf("\n");
    }

    if (printResults) {
        std::vector<double> energyData;
        gatherGlobalEnergies(world, energyData);
        if (is_root) print_results(energyData, "ElementEnergy");
    }

    if (validate) {
        bool valid = true;
        validateResults(world, valid);
        if (!valid) exit_code = 1;
    }

    MPI_Comm_free(&cart);
    MPI_Finalize();
    return exit_code;
}
