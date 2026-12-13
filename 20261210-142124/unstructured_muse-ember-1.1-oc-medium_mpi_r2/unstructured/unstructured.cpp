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

// Material properties for energy transfer
struct Material {
    val_t transfer_coeff;  // Energy transfer coefficient
    val_t external_flow;   // External energy source/sink
};

// Dynamic state for each element (used for reconstruction on rank 0)
struct ElementDynamic {
    val_t current_energy;
    val_t total_flux;
};

// Material type IDs
constexpr idx_t DEFAULT_MAT_ID = 0;
constexpr idx_t INFLOW_MAT_ID = 1;
constexpr idx_t OUTFLOW_MAT_ID = 2;

// Compute energy flux between two elements.  The arithmetic order is
// identical to the original code so per-element results are bit-identical.
inline val_t computeFlux(val_t transfer_coeff, val_t this_energy,
                         val_t connection_flux, val_t other_energy) {
    return (other_energy - this_energy) *
           transfer_coeff * connection_flux * 0.25;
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

// Partition [0,N) into `parts` contiguous blocks; block `idx` gets
// base or base+1 elements (larger blocks first, empty blocks last).
inline void blockRange(int N, int parts, int idx, int& start, int& size) {
    const int base = (parts > 0) ? (N / parts) : 0;
    const int rem = (parts > 0) ? (N % parts) : 0;
    size = base + (idx < rem ? 1 : 0);
    start = idx * base + std::min(idx, rem);
}

// Choose a 2D Cartesian process grid (Px x Py == P) as square as possible,
// which minimises total halo perimeter (communication volume) per rank.
inline void chooseGrid(int P, int& Px, int& Py) {
    Px = 1; Py = P;
    double best = 1e100;
    for (int d = 1; d <= P; ++d) {
        if (P % d != 0) continue;
        const int other = P / d;
        const double score = std::abs(std::log(static_cast<double>(d) / other));
        if (score < best) { best = score; Px = d; Py = other; }
    }
}

// Validate simulation results (rank 0, on the reconstructed global state --
// identical arithmetic/order to the original serial code).
bool validateResults(const std::vector<ElementDynamic>& elements) {
    val_t energy_sum = 0.0;
    val_t flux_sum = 0.0;
    val_t energy_max = std::numeric_limits<val_t>::lowest();
    val_t energy_min = std::numeric_limits<val_t>::max();

    for (const auto& elem : elements) {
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

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0, P = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    const bool isRoot = (rank == 0);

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

    const int N = n_elems_root;
    const int n_elems = N * N;

    // ---- 2D Cartesian decomposition -------------------------------------
    int Px = 1, Py = 1;
    chooseGrid(P, Px, Py);
    const int dims[2] = {Px, Py};
    const int periods[2] = {0, 0};
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart);
    int cartRank = 0;
    MPI_Comm_rank(cart, &cartRank);
    int coords[2] = {0, 0};
    MPI_Cart_coords(cart, cartRank, 2, coords);
    const int cx = coords[0];  // along x (rows, stride N)
    const int cy = coords[1];  // along y (cols)
    const bool cartRoot = (cartRank == 0);
    // World rank of Cartesian rank 0 (the unique printing/reduction root).
    int worldRoot = 0;
    {
        MPI_Group cartGroup, worldGroup;
        MPI_Comm_group(cart, &cartGroup);
        MPI_Comm_group(MPI_COMM_WORLD, &worldGroup);
        const int cartZero = 0;
        MPI_Group_translate_ranks(cartGroup, 1, &cartZero, worldGroup, &worldRoot);
        MPI_Group_free(&cartGroup);
        MPI_Group_free(&worldGroup);
    }
    const bool printRoot = (rank == worldRoot);

    int gx0 = 0, H = 0, gy0 = 0, W = 0;  // tile origin/size (x: rows, y: cols)
    blockRange(N, Px, cx, gx0, H);
    blockRange(N, Py, cy, gy0, W);

    // Cartesian neighbours (-1 == none / outside domain).
    int nbrXm = MPI_PROC_NULL, nbrXp = MPI_PROC_NULL;
    int nbrYm = MPI_PROC_NULL, nbrYp = MPI_PROC_NULL;
    MPI_Cart_shift(cart, 0, 1, &nbrXm, &nbrXp);
    MPI_Cart_shift(cart, 1, 1, &nbrYm, &nbrYp);
    // Sizes of neighbouring tiles (needed to make halo exchanges between
    // empty edge tiles -- possible only when a process-grid dimension
    // exceeds N -- consistently skipped on both sides).
    int nHm = 0, nHp = 0, nWm = 0, nWp = 0;
    if (nbrXm != MPI_PROC_NULL) { int s, z; blockRange(N, Px, cx - 1, s, z); nHm = z; }
    if (nbrXp != MPI_PROC_NULL) { int s, z; blockRange(N, Px, cx + 1, s, z); nHp = z; }
    if (nbrYm != MPI_PROC_NULL) { int s, z; blockRange(N, Py, cy - 1, s, z); nWm = z; }
    if (nbrYp != MPI_PROC_NULL) { int s, z; blockRange(N, Py, cy + 1, s, z); nWp = z; }

    // ---- Local padded tile ------------------------------------------------
    // Owned cells occupy padded rows [1..H], cols [1..W] of an (H+2)x(W+2)
    // array with a 1-cell halo on every side that touches another rank.
    // The four axial neighbours of an owned cell are then at +-1 / +-stride,
    // exactly the unstructured connections of the original mesh (each
    // connection flux is 1.0; neighbour order +x,-x,+y,-y is preserved).
    const int S = W + 2;                 // padded stride
    const size_t padded = static_cast<size_t>(H + 2) * S;
    std::vector<val_t> curE(padded, 0.0), nxtE(padded, 0.0);
    std::vector<val_t> totFlux(padded, 0.0);
    std::vector<val_t> extFlow(padded, 0.0);
    std::vector<val_t> transfer(padded, 0.8);

    // Materials (identical to the original): all share transfer coeff 0.8;
    // only the four global corners carry a nonzero external flow.
    const Material materials[3] = {{0.8, 0.0}, {0.8, 0.5}, {0.8, -0.5}};
    for (int lx = 0; lx < H; ++lx) {
        const int gx = gx0 + lx;
        for (int ly = 0; ly < W; ++ly) {
            const int gy = gy0 + ly;
            idx_t mat = DEFAULT_MAT_ID;
            if ((gx == 0 && gy == 0) || (gx == N - 1 && gy == N - 1)) mat = INFLOW_MAT_ID;
            else if ((gx == 0 && gy == N - 1) || (gx == N - 1 && gy == 0)) mat = OUTFLOW_MAT_ID;
            const size_t p = static_cast<size_t>(lx + 1) * S + (ly + 1);
            extFlow[p] = materials[mat].external_flow;
            transfer[p] = materials[mat].transfer_coeff;
        }
    }

    // Packed buffers for the (strided) left/right halo columns.  Top/bottom
    // halo rows are contiguous in the padded arrays and exchanged in place.
    std::vector<val_t> sendL(H), sendR(H), recvL(H), recvR(H);

    if (printRoot) {
        printf("Unstructured Mesh Energy Transfer Benchmark\n");
        printf("============================================\n");
        printf("Grid size: %d x %d = %d elements\n", N, N, n_elems);
        printf("Iterations: %d\n", n_iters);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("MPI processes: %d (%d x %d Cartesian grid)\n", P, Px, Py);
        printf("\n");
        printf("Building unstructured mesh...\n");
        const size_t static_mem = static_cast<size_t>(n_elems) * (16 + 8 * 16);
        const size_t dynamic_mem = static_cast<size_t>(n_elems) * sizeof(ElementDynamic) * 2;
        const size_t total_mem = static_mem + dynamic_mem;
        printf("Memory usage: %.2f MB (static: %.2f MB, dynamic: %.2f MB)\n",
               total_mem / (1024.0 * 1024.0),
               static_mem / (1024.0 * 1024.0),
               dynamic_mem / (1024.0 * 1024.0));
        printf("Local tile: %d x %d elements per rank (approx.)\n\n", H, W);
    }

    MPI_Barrier(cart);

    // ---- Simulation -------------------------------------------------------
    if (printRoot) printf("Running simulation...\n");
    const auto start = std::chrono::high_resolution_clock::now();

    // Non-blocking halo tags (one exchange per direction per iteration;
    // every iteration waits for completion before the next begins).
    enum { TAG_XM = 101, TAG_XP, TAG_YM, TAG_YP };

    for (int iter = 0; iter < n_iters; ++iter) {
        val_t* __restrict__ cur = curE.data();
        val_t* __restrict__ nxt = nxtE.data();

        MPI_Request reqs[8];
        int nreq = 0;

        // An exchange happens only if both tiles are non-empty along the
        // exchange direction (both sides evaluate the same condition).
        const bool doXm = (nbrXm != MPI_PROC_NULL && H > 0 && nHm > 0 && W > 0);
        const bool doXp = (nbrXp != MPI_PROC_NULL && H > 0 && nHp > 0 && W > 0);
        const bool doYm = (nbrYm != MPI_PROC_NULL && W > 0 && nWm > 0 && H > 0);
        const bool doYp = (nbrYp != MPI_PROC_NULL && W > 0 && nWp > 0 && H > 0);
        if (doYm || doYp) {
            // Pack left/right boundary columns (contiguous send/recv).
            for (int lx = 0; lx < H; ++lx) {
                const size_t row = static_cast<size_t>(lx + 1) * S;
                sendL[lx] = cur[row + 1];       // left owned column
                sendR[lx] = cur[row + W];       // right owned column
            }
        }
        // Post receives first, then sends.  Top/bottom transfer rows
        // directly into/out of the padded halo rows (zero copy).
        if (doXm) {
            MPI_Irecv(cur + 1, W, MPI_DOUBLE, nbrXm, TAG_XM, cart, &reqs[nreq++]);
            MPI_Isend(cur + S + 1, W, MPI_DOUBLE, nbrXm, TAG_XP, cart, &reqs[nreq++]);
        }
        if (doXp) {
            MPI_Irecv(cur + static_cast<size_t>(H + 1) * S + 1, W, MPI_DOUBLE, nbrXp, TAG_XP, cart, &reqs[nreq++]);
            MPI_Isend(cur + static_cast<size_t>(H) * S + 1, W, MPI_DOUBLE, nbrXp, TAG_XM, cart, &reqs[nreq++]);
        }
        if (doYm) {
            MPI_Irecv(recvL.data(), H, MPI_DOUBLE, nbrYm, TAG_YM, cart, &reqs[nreq++]);
            MPI_Isend(sendL.data(), H, MPI_DOUBLE, nbrYm, TAG_YP, cart, &reqs[nreq++]);
        }
        if (doYp) {
            MPI_Irecv(recvR.data(), H, MPI_DOUBLE, nbrYp, TAG_YP, cart, &reqs[nreq++]);
            MPI_Isend(sendR.data(), H, MPI_DOUBLE, nbrYp, TAG_YM, cart, &reqs[nreq++]);
        }

        // Overlap: compute interior cells (neighbours all owned) while the
        // halo exchange is in flight.
        const val_t* __restrict__ ext = extFlow.data();
        const val_t* __restrict__ tr = transfer.data();
        val_t* __restrict__ flux = totFlux.data();

        for (int lx = 1; lx < H - 1; ++lx) {
            const size_t row = static_cast<size_t>(lx + 1) * S;
            for (int ly = 1; ly < W - 1; ++ly) {
                const size_t p = row + (ly + 1);
                const val_t c = cur[p];
                const val_t tc = tr[p];
                val_t total = ext[p];
                total += computeFlux(tc, c, 1.0, cur[p + S]);  // +x neighbour
                total += computeFlux(tc, c, 1.0, cur[p - S]);  // -x neighbour
                total += computeFlux(tc, c, 1.0, cur[p + 1]);  // +y neighbour
                total += computeFlux(tc, c, 1.0, cur[p - 1]);  // -y neighbour
                nxt[p] = c + total;
                flux[p] += std::abs(total);
            }
        }

        if (nreq > 0) MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);

        // Unpack left/right halo columns.
        if (doYm) {
            for (int lx = 0; lx < H; ++lx)
                cur[static_cast<size_t>(lx + 1) * S + 0] = recvL[lx];
        }
        if (doYp) {
            for (int lx = 0; lx < H; ++lx)
                cur[static_cast<size_t>(lx + 1) * S + (W + 1)] = recvR[lx];
        }

        // Boundary cells: may read halo values; a neighbour direction is
        // skipped only on a global domain boundary (as in the original,
        // where such connections simply do not exist).
        for (int lx = 0; lx < H; ++lx) {
            const int gx = gx0 + lx;
            const bool hasXm = (gx > 0);
            const bool hasXp = (gx < N - 1);
            const size_t row = static_cast<size_t>(lx + 1) * S;
            for (int ly = 0; ly < W; ++ly) {
                if (lx > 0 && lx < H - 1 && ly > 0 && ly < W - 1) continue;  // interior done
                const int gy = gy0 + ly;
                const size_t p = row + (ly + 1);
                const val_t c = cur[p];
                const val_t tc = tr[p];
                val_t total = ext[p];
                if (hasXp) total += computeFlux(tc, c, 1.0, cur[p + S]);
                if (hasXm) total += computeFlux(tc, c, 1.0, cur[p - S]);
                if (gy < N - 1) total += computeFlux(tc, c, 1.0, cur[p + 1]);
                if (gy > 0) total += computeFlux(tc, c, 1.0, cur[p - 1]);
                nxt[p] = c + total;
                flux[p] += std::abs(total);
            }
        }

        std::swap(curE, nxtE);  // swap buffers (as in the original)
    }

    MPI_Barrier(cart);
    const auto end = std::chrono::high_resolution_clock::now();
    const auto local_duration_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    long duration_ms = 0;
    MPI_Reduce(&local_duration_ms, &duration_ms, 1, MPI_LONG, MPI_MAX, 0, cart);

    if (printRoot) {
        printf("Computation time: %lld ms\n", static_cast<long long>(duration_ms));
        const int n_measured_iters = std::max(n_iters - 1, 1);
        const double time_per_iter = static_cast<double>(duration_ms) / n_measured_iters;
        const double giga_elems_per_sec =
            (duration_ms > 0)
                ? (static_cast<double>(n_measured_iters) * n_elems) / (duration_ms / 1000.0) / 1e9
                : std::numeric_limits<double>::infinity();
        const double gflops = giga_elems_per_sec * 22.0;
        printf("Performance:\n");
        printf("  Time per iteration: %.4f ms\n", time_per_iter);
        printf("  Elements/sec: %.4f GigaElements/s\n", giga_elems_per_sec);
        printf("  Performance: %.4f GFLOPS\n", gflops);
    }

    // ---- Result hash ------------------------------------------------------
    // The serial hash XORs one term per element (term depends only on the
    // element's global index and values), so XOR-reducing the per-rank
    // partial XORs reproduces the serial hash exactly.
    uint64_t localHash = 0;
    {
        const val_t* __restrict__ e = curE.data();
        const val_t* __restrict__ f = totFlux.data();
        for (int lx = 0; lx < H; ++lx) {
            const size_t row = static_cast<size_t>(lx + 1) * S;
            for (int ly = 0; ly < W; ++ly) {
                const size_t p = row + (ly + 1);
                const uint64_t gi = static_cast<uint64_t>(gx0 + lx) * N + (gy0 + ly);
                const uint64_t* e_ptr = reinterpret_cast<const uint64_t*>(&e[p]);
                const uint64_t* f_ptr = reinterpret_cast<const uint64_t*>(&f[p]);
                localHash ^= (*e_ptr + gi) * 0x9e3779b97f4a7c15ULL;
                localHash ^= (*f_ptr + gi) * 0xbf58476d1ce4e5b9ULL;
            }
        }
    }
    uint64_t globalHash = 0;
    MPI_Reduce(&localHash, &globalHash, 1, MPI_UINT64_T, MPI_BXOR, 0, cart);
    if (printRoot) {
        printf("  Result hash: %016lX\n", globalHash);
        printf("\n");
    }

    // ---- Optional reconstruction of the global state on rank 0 ------------
    // Needed for -r (exact global-order statistics/hash/samples) and -v
    // (exact serial-order sums).  One gather at the end; not timed.
    int exitCode = 0;
    if (printResults || validate) {
        std::vector<int> counts(P), displs(P);
        for (int r = 0; r < P; ++r) {
            int rc[2] = {0, 0};
            MPI_Cart_coords(cart, r, 2, rc);
            int tx0, th, ty0, tw;
            blockRange(N, Px, rc[0], tx0, th);
            blockRange(N, Py, rc[1], ty0, tw);
            counts[r] = th * tw;
            displs[r] = (r == 0) ? 0 : displs[r - 1] + counts[r - 1];
        }

        int totalLocal = H * W;
        std::vector<val_t> packedE(totalLocal);
        for (int lx = 0; lx < H; ++lx)
            for (int ly = 0; ly < W; ++ly)
                packedE[static_cast<size_t>(lx) * W + ly] =
                    curE[static_cast<size_t>(lx + 1) * S + (ly + 1)];

        std::vector<val_t> gatheredE;
        if (cartRoot) gatheredE.resize(static_cast<size_t>(n_elems));
        MPI_Gatherv(packedE.data(), totalLocal, MPI_DOUBLE,
                    cartRoot ? gatheredE.data() : nullptr, counts.data(),
                    displs.data(), MPI_DOUBLE, 0, cart);

        // Second gather (total flux) for validation; all ranks participate.
        std::vector<val_t> gatheredF;
        if (validate) {
            std::vector<val_t> packedF(totalLocal);
            for (int lx = 0; lx < H; ++lx)
                for (int ly = 0; ly < W; ++ly)
                    packedF[static_cast<size_t>(lx) * W + ly] =
                        totFlux[static_cast<size_t>(lx + 1) * S + (ly + 1)];
            if (cartRoot) gatheredF.resize(static_cast<size_t>(n_elems));
            MPI_Gatherv(packedF.data(), totalLocal, MPI_DOUBLE,
                        cartRoot ? gatheredF.data() : nullptr, counts.data(),
                        displs.data(), MPI_DOUBLE, 0, cart);
        }

        std::vector<ElementDynamic> global;
        if (cartRoot) {
            global.resize(static_cast<size_t>(n_elems));
            // Unpack each rank's tile into global row-major order.
            for (int r = 0; r < P; ++r) {
                int rc[2] = {0, 0};
                MPI_Cart_coords(cart, r, 2, rc);
                int tx0, th, ty0, tw;
                blockRange(N, Px, rc[0], tx0, th);
                blockRange(N, Py, rc[1], ty0, tw);
                const val_t* srcE = gatheredE.data() + displs[r];
                const val_t* srcF = validate ? gatheredF.data() + displs[r] : nullptr;
                for (int lx = 0; lx < th; ++lx) {
                    const size_t grow = static_cast<size_t>(tx0 + lx) * N + ty0;
                    for (int ly = 0; ly < tw; ++ly) {
                        global[grow + ly].current_energy = srcE[static_cast<size_t>(lx) * tw + ly];
                        global[grow + ly].total_flux =
                            validate ? srcF[static_cast<size_t>(lx) * tw + ly] : 0.0;
                    }
                }
            }
        }

        if (cartRoot && printResults) {
            std::vector<double> energyData(static_cast<size_t>(n_elems));
            for (int i = 0; i < n_elems; ++i) energyData[i] = global[i].current_energy;
            print_results(energyData, "ElementEnergy");
        }
        if (validate) {
            bool valid = false;
            if (cartRoot) valid = validateResults(global);
            MPI_Bcast(&valid, 1, MPI_C_BOOL, 0, cart);
            if (!valid) exitCode = 1;
        }
    }

    MPI_Comm_free(&cart);
    MPI_Finalize();
    return exitCode;
}
