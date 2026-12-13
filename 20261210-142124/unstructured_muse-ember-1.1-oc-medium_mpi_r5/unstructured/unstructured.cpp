#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

// Types to represent unstructured mesh elements
using idx_t = uint64_t;
using val_t = double;

// Material properties for energy transfer
struct Material {
    val_t transfer_coeff;  // Energy transfer coefficient
    val_t external_flow;   // External energy source/sink
};

// Dynamic state for each element (kept for validation / hashing on rank 0)
struct ElementDynamic {
    val_t current_energy;
    val_t total_flux;
};

// Material type IDs
constexpr idx_t DEFAULT_MAT_ID = 0;
constexpr idx_t INFLOW_MAT_ID = 1;
constexpr idx_t OUTFLOW_MAT_ID = 2;

// ---------------------------------------------------------------------------
// Balanced 1-D stripe partition helpers.
// Stripe `s` of `total` items split into `stripes` parts; sizes differ by
// at most one and the first `total % stripes` stripes get one extra item.
// Works also when stripes > total (trailing stripes are empty).
// ---------------------------------------------------------------------------
inline int stripeSize(const int total, const int stripes, const int s) {
    const int base = total / stripes;
    const int rem = total % stripes;
    return base + (s < rem ? 1 : 0);
}
inline int stripeStart(const int total, const int stripes, const int s) {
    const int base = total / stripes;
    const int rem = total % stripes;
    return s * base + std::min(s, rem);
}
inline int stripeOf(const int pos, const int total, const int stripes) {
    const int base = total / stripes;
    const int rem = total % stripes;
    const int wide = rem * (base + 1);  // items covered by the wider stripes
    if (pos < wide) return pos / (base + 1);
    return rem + (pos - wide) / base;  // base > 0 here whenever pos < total
}

// ---------------------------------------------------------------------------
// Distributed mesh.
//
// The global NxN grid is split into a 2-D array of rectangular tiles
// (px * py == P ranks, px/py chosen near sqrt(P) so each tile's perimeter,
// and hence its halo, is minimal).  Each rank owns one tile, builds only
// its own elements plus a ghost layer of remote neighbours, and stores the
// connectivity in compact CSR form:
//   conn_ptr[i] .. conn_ptr[i+1)  -> entries in conn_idx / conn_flux
// conn_idx is a *unified* index: [0, n_local) are local elements and
// [n_local, n_local+n_ghost) are ghost elements whose current_energy is
// refreshed by halo exchange at the start of every iteration.  Only
// current_energy crosses the wire: the flux kernel never reads a
// neighbour's total_flux.
// ---------------------------------------------------------------------------
struct DistributedMesh {
    int n_root = 0;
    int rank = 0;
    int size = 1;
    int px = 1, py = 1;                 // tile grid dimensions
    int x0 = 0, y0 = 0, h = 0, w = 0;   // this rank's tile (x,y ranges)
    int n_local = 0;
    int n_ghost = 0;

    std::vector<Material> materials;
    std::vector<int> conn_ptr;          // CSR, size n_local+1
    std::vector<int> conn_idx;          // unified neighbour indices
    std::vector<val_t> conn_flux;       // per-connection flux coefficient
    std::vector<val_t> ext_flow;        // per-element external flow
    std::vector<val_t> coeff;           // per-element transfer coefficient
    std::vector<int> boundary;          // tile-perimeter elements (CSR path)

    // Halo exchange plan, grouped by peer rank.
    struct Peer {
        int peer;
        int send_off;   // offset into export_idx / send buffer
        int send_cnt;
        int recv_off;   // offset into ghost range (ghosts sorted by owner)
        int recv_cnt;
    };
    std::vector<Peer> peers;
    std::vector<int> export_idx;        // local indices to send, grouped by peer

    int tileX0(int rx) const { return stripeStart(n_root, px, rx); }
    int tileH(int rx) const { return stripeSize(n_root, px, rx); }
    int tileY0(int ry) const { return stripeStart(n_root, py, ry); }
    int tileW(int ry) const { return stripeSize(n_root, py, ry); }

    int ownerOf(const int gx, const int gy) const {
        const int rx = stripeOf(gx, n_root, px);
        const int ry = stripeOf(gy, n_root, py);
        return rx * py + ry;
    }
    int localIdx(const int gx, const int gy) const {
        return (gx - x0) * w + (gy - y0);
    }
};

// Build this rank's tile of the square grid (same construction/order as the
// serial code: neighbours (1,0), (-1,0), (0,1), (0,-1), flux 1.0).
void buildLocalMesh(DistributedMesh& m, const int n_root) {
    static constexpr int offsets[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

    m.n_root = n_root;
    m.materials.emplace_back(Material{0.8, 0.0});    // Default material
    m.materials.emplace_back(Material{0.8, 0.5});    // Inflow material
    m.materials.emplace_back(Material{0.8, -0.5});   // Outflow material

    // Tile grid: px <= py, px*py == size, px as close to sqrt(size) as possible.
    int px = 1;
    for (int d = 1; static_cast<int64_t>(d) * d <= m.size; ++d)
        if (m.size % d == 0) px = d;
    m.px = px;
    m.py = m.size / px;

    const int rx = m.rank / m.py;
    const int ry = m.rank % m.py;
    m.x0 = m.tileX0(rx);
    m.h = m.tileH(rx);
    m.y0 = m.tileY0(ry);
    m.w = m.tileW(ry);
    m.n_local = m.h * m.w;

    const int last = n_root - 1;

    // Pass 1: collect the set of remote (ghost) elements we depend on.
    std::vector<idx_t> ghost_globals;
    for (int x = m.x0; x < m.x0 + m.h; ++x) {
        for (int y = m.y0; y < m.y0 + m.w; ++y) {
            for (const auto& off : offsets) {
                const int nx = x + off[0], ny = y + off[1];
                if (nx < 0 || nx >= n_root || ny < 0 || ny >= n_root) continue;
                if (m.ownerOf(nx, ny) != m.rank)
                    ghost_globals.push_back(static_cast<idx_t>(nx) * n_root + ny);
            }
        }
    }
    std::sort(ghost_globals.begin(), ghost_globals.end());
    ghost_globals.erase(std::unique(ghost_globals.begin(), ghost_globals.end()),
                          ghost_globals.end());
    // Order ghosts by (owner rank, global index) so each peer's ghost block
    // is contiguous in the unified index space.
    std::sort(ghost_globals.begin(), ghost_globals.end(),
              [&](idx_t a, idx_t b) {
                  const int oa = m.ownerOf(static_cast<int>(a / n_root),
                                           static_cast<int>(a % n_root));
                  const int ob = m.ownerOf(static_cast<int>(b / n_root),
                                           static_cast<int>(b % n_root));
                  return oa != ob ? oa < ob : a < b;
              });
    m.n_ghost = static_cast<int>(ghost_globals.size());
    std::unordered_map<idx_t, int> ghost_id;
    ghost_id.reserve(ghost_globals.size() * 2 + 1);
    for (int i = 0; i < m.n_ghost; ++i) ghost_id[ghost_globals[i]] = i;

    // Pass 2: CSR connectivity, material data, interior/boundary split.
    m.conn_ptr.assign(m.n_local + 1, 0);
    m.ext_flow.resize(m.n_local);
    m.coeff.resize(m.n_local);
    m.conn_idx.reserve(static_cast<size_t>(std::max(m.n_local, 1)) * 4);
    m.conn_flux.reserve(static_cast<size_t>(std::max(m.n_local, 1)) * 4);
    m.boundary.reserve(std::min(m.n_local, 2 * (m.h + m.w) + 4));

    int li = 0;
    for (int x = m.x0; x < m.x0 + m.h; ++x) {
        for (int y = m.y0; y < m.y0 + m.w; ++y, ++li) {
            // Material: same assignments / overwrite order as serial code.
            idx_t mat = DEFAULT_MAT_ID;
            if (x == 0 && y == 0) mat = INFLOW_MAT_ID;
            if (x == 0 && y == last) mat = OUTFLOW_MAT_ID;
            if (x == last && y == 0) mat = OUTFLOW_MAT_ID;
            if (x == last && y == last) mat = INFLOW_MAT_ID;
            m.ext_flow[li] = m.materials[mat].external_flow;
            m.coeff[li] = m.materials[mat].transfer_coeff;

            // Tile-perimeter elements go through the generic CSR path (they
            // may need ghosts); strictly-interior ones use the structured
            // fast path in runSimulation().
            const bool is_boundary = (x == m.x0 || x == m.x0 + m.h - 1 ||
                                      y == m.y0 || y == m.y0 + m.w - 1);
            for (const auto& off : offsets) {
                const int nx = x + off[0], ny = y + off[1];
                if (nx < 0 || nx >= n_root || ny < 0 || ny >= n_root) continue;
                int uidx;
                if (m.ownerOf(nx, ny) == m.rank) {
                    uidx = m.localIdx(nx, ny);
                } else {
                    uidx = m.n_local + ghost_id[static_cast<idx_t>(nx) * n_root + ny];
                }
                m.conn_idx.push_back(uidx);
                m.conn_flux.push_back(1.0);
            }
            m.conn_ptr[li + 1] = static_cast<int>(m.conn_idx.size());
            if (is_boundary) m.boundary.push_back(li);
        }
    }

    // Export plan: local element L must be sent to rank r if some element
    // owned by r is adjacent to L.  Derivable locally: for every ghost G
    // (owned by r), its neighbours that are ours are exported to r.
    std::vector<std::pair<int, int>> exports;  // (target rank, local idx)
    for (idx_t g : ghost_globals) {
        const int gx = static_cast<int>(g / n_root);
        const int gy = static_cast<int>(g % n_root);
        const int target = m.ownerOf(gx, gy);
        for (const auto& off : offsets) {
            const int nx = gx + off[0], ny = gy + off[1];
            if (nx < 0 || nx >= n_root || ny < 0 || ny >= n_root) continue;
            if (m.ownerOf(nx, ny) == m.rank)
                exports.emplace_back(target, m.localIdx(nx, ny));
        }
    }
    std::sort(exports.begin(), exports.end());
    exports.erase(std::unique(exports.begin(), exports.end()), exports.end());

    // Merge send/recv groups by peer rank (both lists are peer-sorted).
    std::vector<DistributedMesh::Peer> peers;
    size_t ei = 0;
    int gi = 0;
    while (ei < exports.size() || gi < m.n_ghost) {
        int peer;
        if (gi >= m.n_ghost) peer = exports[ei].first;
        else if (ei >= exports.size())
            peer = m.ownerOf(static_cast<int>(ghost_globals[gi] / n_root),
                             static_cast<int>(ghost_globals[gi] % n_root));
        else
            peer = std::min(exports[ei].first,
                            m.ownerOf(static_cast<int>(ghost_globals[gi] / n_root),
                                      static_cast<int>(ghost_globals[gi] % n_root)));
        DistributedMesh::Peer p{peer, 0, 0, 0, 0};
        p.send_off = static_cast<int>(m.export_idx.size());
        while (ei < exports.size() && exports[ei].first == peer) {
            m.export_idx.push_back(exports[ei].second);
            ++ei;
        }
        p.send_cnt = static_cast<int>(m.export_idx.size()) - p.send_off;
        p.recv_off = gi;
        while (gi < m.n_ghost &&
               m.ownerOf(static_cast<int>(ghost_globals[gi] / n_root),
                         static_cast<int>(ghost_globals[gi] % n_root)) == peer)
            ++gi;
        p.recv_cnt = gi - p.recv_off;
        peers.push_back(p);
    }
    m.peers = std::move(peers);
}

// Run simulation for n_iters iterations on this rank's tile.
// Buffers hold [local | ghost] energies; only `current_energy` is exchanged.
// On return, out_energy/out_flux hold this rank's elements in local order.
void runSimulation(const DistributedMesh& m, const int n_iters,
                   std::vector<val_t>& out_energy, std::vector<val_t>& out_flux) {
    const int nl = m.n_local;
    const int nbuf = nl + m.n_ghost;
    out_energy.assign(nl, 0.0);
    out_flux.assign(nl, 0.0);
    if (nl == 0 || n_iters == 0) return;  // empty tile or no iterations

    std::vector<val_t> bufA(nbuf, 0.0), bufB(nbuf, 0.0);
    std::vector<val_t> cum_flux(nl, 0.0);
    val_t* cur = bufA.data();
    val_t* nxt = bufB.data();

    const int* conn_ptr = m.conn_ptr.data();
    const int* conn_idx = m.conn_idx.data();
    const val_t* conn_flux = m.conn_flux.data();
    const val_t* ext_flow = m.ext_flow.data();
    const val_t* coeff = m.coeff.data();

    std::vector<val_t> sendbuf(m.export_idx.size());

    // Persistent halo requests, one set per double-buffer parity (receive
    // buffers alternate with cur/nxt).  Started with a single Startall per
    // iteration, avoiding repeated request creation.
    int nreq = 0;
    for (const auto& p : m.peers) nreq += (p.recv_cnt > 0) + (p.send_cnt > 0);
    std::vector<MPI_Request> reqs_par[2];
    if (nreq > 0) {
        val_t* bufs[2] = {bufA.data(), bufB.data()};
        for (int par = 0; par < 2; ++par) {
            reqs_par[par].assign(nreq, MPI_REQUEST_NULL);
            int r = 0;
            for (const auto& p : m.peers) {
                if (p.recv_cnt > 0)
                    MPI_Recv_init(bufs[par] + nl + p.recv_off, p.recv_cnt, MPI_DOUBLE,
                                  p.peer, 0, MPI_COMM_WORLD, &reqs_par[par][r++]);
                if (p.send_cnt > 0)
                    MPI_Send_init(sendbuf.data() + p.send_off, p.send_cnt, MPI_DOUBLE,
                                  p.peer, 0, MPI_COMM_WORLD, &reqs_par[par][r++]);
            }
        }
    }

    const auto compute = [&](const int* elems, const int count) {
        for (int e = 0; e < count; ++e) {
            const int i = elems[e];
            const val_t cur_e = cur[i];
            const val_t c = coeff[i];
            val_t total_flux = ext_flow[i];
            for (int j = conn_ptr[i]; j < conn_ptr[i + 1]; ++j) {
                total_flux += (cur[conn_idx[j]] - cur_e) * c * conn_flux[j] * 0.25;
            }
            nxt[i] = cur_e + total_flux;
            cum_flux[i] += std::abs(total_flux);
        }
    };

    // Structured fast path for strictly-interior tile elements: all four
    // neighbours are local at fixed offsets (+w, -w, +1, -1) and every
    // connection flux is 1.0.  The neighbour order and the arithmetic
    // expression are identical to the serial/CSR path, so results are
    // bit-identical; only the indirect indexing is eliminated, which lets
    // the compiler vectorise across elements.
    const auto compute_interior = [&]() {
        const int hh = m.h, ww = m.w;
        if (hh < 3 || ww < 3) return;
        val_t* __restrict__ nxt_r = nxt;
        val_t* __restrict__ cum_r = cum_flux.data();
        const val_t* __restrict__ cur_r = cur;
        const val_t* __restrict__ ext_r = ext_flow;
        const val_t* __restrict__ coeff_r = coeff;
        for (int lx = 1; lx < hh - 1; ++lx) {
            const int base = lx * ww;
            for (int ly = 1; ly < ww - 1; ++ly) {
                const int i = base + ly;
                const val_t cur_e = cur_r[i];
                const val_t c = coeff_r[i];
                val_t total_flux = ext_r[i];
                total_flux += (cur_r[i + ww] - cur_e) * c * 1.0 * 0.25;
                total_flux += (cur_r[i - ww] - cur_e) * c * 1.0 * 0.25;
                total_flux += (cur_r[i + 1] - cur_e) * c * 1.0 * 0.25;
                total_flux += (cur_r[i - 1] - cur_e) * c * 1.0 * 0.25;
                nxt_r[i] = cur_e + total_flux;
                cum_r[i] += std::abs(total_flux);
            }
        }
    };

    for (int iter = 0; iter < n_iters; ++iter) {
        // Pack exports from the current buffer, start the persistent halo
        // exchange into this parity's ghost slots, then do the interior
        // work while the halo is in flight.
        for (const auto& p : m.peers) {
            val_t* sb = sendbuf.data() + p.send_off;
            for (int k = 0; k < p.send_cnt; ++k)
                sb[k] = cur[m.export_idx[p.send_off + k]];
        }
        if (nreq > 0) MPI_Startall(nreq, reqs_par[iter & 1].data());
        compute_interior();
        if (nreq > 0)
            MPI_Waitall(nreq, reqs_par[iter & 1].data(), MPI_STATUSES_IGNORE);
        compute(m.boundary.data(), static_cast<int>(m.boundary.size()));
        std::swap(cur, nxt);
    }
    for (int par = 0; par < 2; ++par)
        for (auto& r : reqs_par[par]) MPI_Request_free(&r);

    std::copy(cur, cur + nl, out_energy.begin());
    out_flux = cum_flux;
}

// Validate simulation results (identical arithmetic/output to serial code)
bool validateResults(const std::vector<ElementDynamic>& elems) {
    val_t energy_sum = 0.0;
    val_t flux_sum = 0.0;
    val_t energy_max = std::numeric_limits<val_t>::lowest();
    val_t energy_min = std::numeric_limits<val_t>::max();

    for (const auto& elem : elems) {
        energy_sum += elem.current_energy;
        flux_sum += elem.total_flux;
        energy_max = std::max(elem.current_energy, energy_max);
        energy_min = std::min(elem.current_energy, energy_min);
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

// Compute a simple hash of the results for verification (serial semantics)
uint64_t computeHash(const std::vector<ElementDynamic>& elements) {
    uint64_t hash = 0;
    for (size_t i = 0; i < elements.size(); ++i) {
        const uint64_t* e_ptr = reinterpret_cast<const uint64_t*>(&elements[i].current_energy);
        const uint64_t* f_ptr = reinterpret_cast<const uint64_t*>(&elements[i].total_flux);
        hash ^= (*e_ptr + i) * 0x9e3779b97f4a7c15ULL;
        hash ^= (*f_ptr + i) * 0xbf58476d1ce4e5b9ULL;
    }
    return hash;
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
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const bool isRoot = (rank == 0);

    int n_elems_root = 512;
    int n_iters = 10;
    bool validate = false;
    bool printResults = false;
    bool badArgs = false;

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
            if (isRoot) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (isRoot) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            badArgs = true;
            break;
        }
    }
    if (badArgs) {
        MPI_Finalize();
        return 1;
    }
    if (n_elems_root <= 0 || n_iters < 0) {
        if (isRoot) printf("Error: grid size must be positive and iterations non-negative\n");
        MPI_Finalize();
        return 1;
    }

    const int64_t n_elems64 = static_cast<int64_t>(n_elems_root) * n_elems_root;

    if (isRoot) {
        printf("Unstructured Mesh Energy Transfer Benchmark\n");
        printf("============================================\n");
        printf("Grid size: %d x %d = %lld elements\n", n_elems_root, n_elems_root,
               static_cast<long long>(n_elems64));
        printf("Iterations: %d\n", n_iters);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("\n");
        printf("Building unstructured mesh...\n");
    }

    DistributedMesh mesh;
    mesh.rank = rank;
    mesh.size = size;
    buildLocalMesh(mesh, n_elems_root);

    if (isRoot) {
        constexpr size_t static_sz = sizeof(idx_t) * 2 + sizeof(idx_t) * 8 + sizeof(val_t) * 8;
        const size_t static_mem = static_cast<size_t>(n_elems64) * static_sz;
        const size_t dynamic_mem = static_cast<size_t>(n_elems64) * sizeof(ElementDynamic) * 2;
        const size_t total_mem = static_mem + dynamic_mem;
        printf("Memory usage: %.2f MB (static: %.2f MB, dynamic: %.2f MB)\n",
               total_mem / (1024.0 * 1024.0),
               static_mem / (1024.0 * 1024.0),
               dynamic_mem / (1024.0 * 1024.0));
        printf("\n");
        printf("Running simulation...\n");
    }

    std::vector<val_t> myEnergy, myFlux;
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();
    runSimulation(mesh, n_iters, myEnergy, myFlux);
    auto end = std::chrono::high_resolution_clock::now();
    const double local_duration_ms_d =
        std::chrono::duration<double, std::milli>(end - start).count();
    double duration_ms_d = 0.0;
    MPI_Reduce(&local_duration_ms_d, &duration_ms_d, 1, MPI_DOUBLE,
               MPI_MAX, 0, MPI_COMM_WORLD);

    // Reassemble the full state on rank 0 (post-timing): one Gatherv of
    // (energy, total_flux) pairs in rank order, then permute each tile's
    // chunk into global grid order.  Rank 0 then runs the exact serial
    // hash / validation / results printing on the global arrays.
    std::vector<ElementDynamic> full;
    if (isRoot) {
        std::vector<int> counts(size);
        MPI_Gather(&mesh.n_local, 1, MPI_INT, counts.data(), 1, MPI_INT, 0,
                   MPI_COMM_WORLD);
        std::vector<int> displs(size, 0);
        for (int r = 1; r < size; ++r) displs[r] = displs[r - 1] + 2 * counts[r - 1];
        std::vector<double> gathered(static_cast<size_t>(n_elems64) * 2);
        std::vector<double> localbuf;
        localbuf.resize(static_cast<size_t>(mesh.n_local) * 2);
        for (int i = 0; i < mesh.n_local; ++i) {
            localbuf[2 * i] = myEnergy[i];
            localbuf[2 * i + 1] = myFlux[i];
        }
        std::vector<int> recvcounts(size);
        for (int r = 0; r < size; ++r) recvcounts[r] = 2 * counts[r];
        MPI_Gatherv(localbuf.data(), mesh.n_local * 2, MPI_DOUBLE, gathered.data(),
                    recvcounts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        full.resize(static_cast<size_t>(n_elems64));
        // Tile geometry for every rank, recomputed with the same rules.
        DistributedMesh probe;
        probe.n_root = n_elems_root;
        probe.size = size;
        {
            int px1 = 1;
            for (int d = 1; static_cast<int64_t>(d) * d <= size; ++d)
                if (size % d == 0) px1 = d;
            probe.px = px1;
            probe.py = size / px1;
        }
        for (int r = 0; r < size; ++r) {
            const int rx = r / probe.py, ry = r % probe.py;
            const int tx0 = probe.tileX0(rx), th = probe.tileH(rx);
            const int ty0 = probe.tileY0(ry), tw = probe.tileW(ry);
            int li = 0;
            for (int x = tx0; x < tx0 + th; ++x)
                for (int y = ty0; y < ty0 + tw; ++y, ++li) {
                    const size_t g = static_cast<size_t>(x) * n_elems_root + y;
                    full[g].current_energy = gathered[displs[r] + 2 * li];
                    full[g].total_flux = gathered[displs[r] + 2 * li + 1];
                }
        }
    } else {
        MPI_Gather(&mesh.n_local, 1, MPI_INT, nullptr, 0, MPI_INT, 0, MPI_COMM_WORLD);
        std::vector<double> localbuf(static_cast<size_t>(mesh.n_local) * 2);
        for (int i = 0; i < mesh.n_local; ++i) {
            localbuf[2 * i] = myEnergy[i];
            localbuf[2 * i + 1] = myFlux[i];
        }
        MPI_Gatherv(localbuf.data(), mesh.n_local * 2, MPI_DOUBLE, nullptr, nullptr,
                    nullptr, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }

    if (isRoot) {
        printf("Computation time: %.6f ms\n", duration_ms_d);

        const int n_measured_iters = std::max(n_iters - 1, 1);
        const double time_per_iter = duration_ms_d / n_measured_iters;
        const double giga_elems_per_sec =
            (n_measured_iters * static_cast<double>(n_elems64)) /
            (duration_ms_d / 1000.0) / 1e9;
        const double gflops = giga_elems_per_sec * 22.0;

        printf("Performance:\n");
        printf("  Time per iteration: %.4f ms\n", time_per_iter);
        printf("  Elements/sec: %.4f GigaElements/s\n", giga_elems_per_sec);
        printf("  Performance: %.4f GFLOPS\n", gflops);

        const uint64_t hash = computeHash(full);
        printf("  Result hash: %016lX\n", hash);
        printf("\n");

        if (printResults) {
            std::vector<double> energyData;
            energyData.reserve(full.size());
            for (const auto& elem : full) energyData.push_back(elem.current_energy);
            print_results(energyData, "ElementEnergy");
        }
    }

    bool valid = true;
    if (validate && isRoot) valid = validateResults(full);
    // Broadcast validity so every rank exits with the same status.
    MPI_Bcast(&valid, 1, MPI_CXX_BOOL, 0, MPI_COMM_WORLD);

    MPI_Finalize();
    return valid ? 0 : 1;
}
