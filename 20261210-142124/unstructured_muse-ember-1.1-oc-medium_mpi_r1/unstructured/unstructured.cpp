#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <inttypes.h>
#include <limits>
#include <map>
#include <numeric>
#include <utility>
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

// Static connectivity information for each element (global/logical layout,
// retained for memory accounting; each rank stores only its owned subset).
struct ElementStatic {
    idx_t material_idx;
    idx_t num_connections;
    idx_t connected_idx[MAX_CONNECTIONS];     // Indices of connected elements
    val_t connected_flux[MAX_CONNECTIONS];    // Flux coefficients for each connection
};

// Dynamic state for each element (used on the root for validation/gather)
struct ElementDynamic {
    val_t current_energy;
    val_t total_flux;
};

// Material type IDs
constexpr idx_t DEFAULT_MAT_ID = 0;
constexpr idx_t INFLOW_MAT_ID = 1;
constexpr idx_t OUTFLOW_MAT_ID = 2;

namespace {

// ---- Strip decomposition helpers -------------------------------------------
// Split [0, n) into `parts` contiguous strips (sizes differ by at most one).
inline int stripStart(const int n, const int parts, const int coord) {
    const int base = n / parts;
    const int rem = n % parts;
    return coord * base + std::min(coord, rem);
}
inline int stripSize(const int n, const int parts, const int coord) {
    const int base = n / parts;
    const int rem = n % parts;
    return base + (coord < rem ? 1 : 0);
}
inline int stripCoordOf(const int n, const int parts, const int g) {
    const int base = n / parts;
    const int rem = n % parts;
    const int big = base + 1;
    if (g < rem * big) return g / big;
    return rem + (g - rem * big) / base;  // base >= 1 here (g >= rem*big <= n)
}

// Choose a 2-D Cartesian process grid (sharing factorisation of P) with
// near-square blocks, minimising the halo perimeter per rank.
void chooseDims(const int P, const int N, int& dims0, int& dims1) {
    dims0 = 1;
    dims1 = P;
    if (P <= 1) return;
    bool found = false;
    long bestScore = std::numeric_limits<long>::max();
    long bestImbalance = std::numeric_limits<long>::max();
    for (int d0 = 1; d0 <= P; ++d0) {
        if (P % d0 != 0) continue;
        const int d1 = P / d0;
        if (d0 > N || d1 > N) continue;  // avoid empty strips when possible
        const long nx = (N + d0 - 1) / d0;
        const long ny = (N + d1 - 1) / d1;
        const long score = nx + ny;                       // halo perimeter proxy
        const long imbalance = std::llabs(nx - ny);
        if (!found || score < bestScore ||
            (score == bestScore && imbalance < bestImbalance)) {
            found = true;
            bestScore = score;
            bestImbalance = imbalance;
            dims0 = d0;
            dims1 = d1;
        }
    }
    if (!found) { dims0 = P; dims1 = 1; }  // generic ghost exchange handles empty ranks
}

// One communication partner: persistent send/recv requests + packed buffer.
struct CommPair {
    int rank = -1;
    std::vector<int> sendLocal;      // owned indices needed by `rank` (sorted)
    std::vector<double> sendBuf;     // packed energies sent to `rank`
    MPI_Request sendReq = MPI_REQUEST_NULL;
    MPI_Request recvReq = MPI_REQUEST_NULL;
};

struct LocalWorld {
    int nx = 0, ny = 0;              // local block extents
    int xs = 0, ys = 0;              // global origin of the block
    int nlocal = 0;
    int nghost = 0;
    std::vector<double> energy[2];   // double-buffered owned energies
    std::vector<double> totalFlux;   // owned accumulated |flux|
    std::vector<double> ghostEnergy; // current ghost energies (nghost)
    std::vector<double> coeff;       // per-owned-element transfer coefficient
    std::vector<double> extFlow;     // per-owned-element external flow
    // Neighbour connectivity (original order preserved).
    // Encoded neighbour index: >=0 owned index, <0 => ghost index -1-encoded.
    std::vector<int> neighStart;     // nlocal+1
    std::vector<int> neighIdx;       // flat encoded indices
    std::vector<double> connFlux;    // flat flux coefficients
    std::vector<int> interiorItems;  // owned indices with only owned neighbours
    std::vector<int> boundaryItems;  // owned indices needing ghost values
    std::vector<CommPair> comms;
    std::vector<MPI_Request> commReqs;
};

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Grid size (NxN elements) (default: 512)\n");
    printf("  -i <num>     Number of simulation iterations (default: 10)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

}  // namespace

int main(int argc, char** argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    (void)provided;

    int rank = 0, P = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    const bool isRoot = (rank == 0);

    int n_elems_root = 512;
    int n_iters = 10;
    bool validate = false;
    bool printResults = false;
    int exitCode = 0;
    bool earlyExit = false;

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
            earlyExit = true;
            break;
        } else {
            if (isRoot) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            exitCode = 1;
            earlyExit = true;
            break;
        }
    }
    if (earlyExit) {
        MPI_Finalize();
        return exitCode;
    }
    if (n_elems_root <= 0 || n_iters < 0) {
        if (isRoot) printf("ERROR: invalid grid size / iteration count\n");
        MPI_Finalize();
        return 1;
    }

    const int N = n_elems_root;
    const size_t n_elems = static_cast<size_t>(N) * static_cast<size_t>(N);

    // Replicated materials (identical on every rank).
    const std::vector<Material> materials = {
        Material{0.8, 0.0},   // DEFAULT_MAT_ID
        Material{0.8, 0.5},   // INFLOW_MAT_ID
        Material{0.8, -0.5},  // OUTFLOW_MAT_ID
    };

    // 2-D Cartesian decomposition (reorder=0 => rank order matches the
    // lexicographic (cx, cy) block order == global element order's blocks).
    int dims[2];
    chooseDims(P, N, dims[0], dims[1]);
    const int periods[2] = {0, 0};
    MPI_Comm cart = MPI_COMM_NULL;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart);
    int coords[2] = {0, 0};
    MPI_Cart_coords(cart, rank, 2, coords);
    const int cx = coords[0], cy = coords[1];

    auto ownerRankOf = [&](const int gx, const int gy) {
        const int c[2] = {stripCoordOf(N, dims[0], gx), stripCoordOf(N, dims[1], gy)};
        int r = -1;
        MPI_Cart_rank(cart, c, &r);
        return r;
    };

    LocalWorld W;
    W.xs = stripStart(N, dims[0], cx);
    W.ys = stripStart(N, dims[1], cy);
    W.nx = stripSize(N, dims[0], cx);
    W.ny = stripSize(N, dims[1], cy);
    W.nlocal = W.nx * W.ny;

    if (isRoot) {
        printf("Unstructured Mesh Energy Transfer Benchmark\n");
        printf("============================================\n");
        printf("Grid size: %d x %d = %zu elements\n", N, N, n_elems);
        printf("Iterations: %d\n", n_iters);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("MPI processes: %d (%dx%d Cartesian grid)\n", P, dims[0], dims[1]);
        printf("\n");
        printf("Building unstructured mesh...\n");
        const size_t static_mem = n_elems * sizeof(ElementStatic);
        const size_t dynamic_mem = n_elems * sizeof(ElementDynamic) * 2;
        printf("Memory usage: %.2f MB (static: %.2f MB, dynamic: %.2f MB)\n",
               (static_mem + dynamic_mem) / (1024.0 * 1024.0),
               static_mem / (1024.0 * 1024.0),
               dynamic_mem / (1024.0 * 1024.0));
        printf("\n");
        printf("Running simulation...\n");
        fflush(stdout);
    }

    // ---- Build local mesh: owned elements, neighbours, ghosts --------------
    // First pass: collect distinct remote neighbour global ids.
    const int offsets[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    const auto localIndexOf = [&](const int gx, const int gy) {
        return (gx - W.xs) * W.ny + (gy - W.ys);
    };
    const auto isLocal = [&](const int gx, const int gy) {
        return gx >= W.xs && gx < W.xs + W.nx && gy >= W.ys && gy < W.ys + W.ny;
    };

    std::vector<int64_t> remoteGlobals;
    remoteGlobals.reserve(static_cast<size_t>(W.nlocal) / 4 + 16);
    for (int lx = 0; lx < W.nx; ++lx) {
        const int gx = W.xs + lx;
        for (int ly = 0; ly < W.ny; ++ly) {
            const int gy = W.ys + ly;
            for (const auto& off : offsets) {
                const int ngx = gx + off[0];
                const int ngy = gy + off[1];
                if (ngx < 0 || ngx >= N || ngy < 0 || ngy >= N) continue;
                if (!isLocal(ngx, ngy))
                    remoteGlobals.push_back(static_cast<int64_t>(ngx) * N + ngy);
            }
        }
    }
    std::sort(remoteGlobals.begin(), remoteGlobals.end());
    remoteGlobals.erase(std::unique(remoteGlobals.begin(), remoteGlobals.end()),
                         remoteGlobals.end());

    // Order ghosts grouped by owning rank, then by global id. This order is
    // exactly the sender's packed order (sender sorts by its local index,
    // which increases monotonically with global id), so receives land
    // directly in ghostEnergy at the right slots.
    std::vector<std::pair<int, int64_t>> ghostByOwner;
    ghostByOwner.reserve(remoteGlobals.size());
    for (const int64_t g : remoteGlobals) {
        const int gx = static_cast<int>(g / N);
        const int gy = static_cast<int>(g % N);
        ghostByOwner.emplace_back(ownerRankOf(gx, gy), g);
    }
    std::sort(ghostByOwner.begin(), ghostByOwner.end());
    std::map<int, std::pair<int, int>> recvByOwner;  // rank -> (start, count)
    std::vector<int64_t> ghostGlobals;
    ghostGlobals.reserve(ghostByOwner.size());
    for (const auto& pr : ghostByOwner) {
        auto it = recvByOwner.find(pr.first);
        if (it == recvByOwner.end())
            recvByOwner[pr.first] = {static_cast<int>(ghostGlobals.size()), 0};
        recvByOwner[pr.first].second += 1;
        ghostGlobals.push_back(pr.second);
    }
    W.nghost = static_cast<int>(ghostGlobals.size());
    std::map<int64_t, int> ghostSlotOf;
    for (int i = 0; i < W.nghost; ++i) ghostSlotOf[ghostGlobals[i]] = i;

    // Second pass: connectivity, material data and send lists.
    W.energy[0].assign(static_cast<size_t>(W.nlocal), 0.0);
    W.energy[1].assign(static_cast<size_t>(W.nlocal), 0.0);
    W.totalFlux.assign(static_cast<size_t>(W.nlocal), 0.0);
    W.ghostEnergy.assign(static_cast<size_t>(W.nghost), 0.0);
    W.coeff.resize(static_cast<size_t>(W.nlocal));
    W.extFlow.resize(static_cast<size_t>(W.nlocal));
    W.neighStart.resize(static_cast<size_t>(W.nlocal) + 1);
    W.neighIdx.reserve(static_cast<size_t>(W.nlocal) * 4);
    W.connFlux.reserve(static_cast<size_t>(W.nlocal) * 4);
    W.interiorItems.reserve(static_cast<size_t>(W.nlocal));
    W.boundaryItems.reserve(static_cast<size_t>(W.nlocal) / 8 + 16);
    std::map<int, std::vector<int>> sendByOwner;

    const int last = N - 1;
    for (int lx = 0; lx < W.nx; ++lx) {
        const int gx = W.xs + lx;
        for (int ly = 0; ly < W.ny; ++ly) {
            const int gy = W.ys + ly;
            const int li = localIndexOf(gx, gy);
            W.neighStart[li] = static_cast<int>(W.neighIdx.size());

            // Material with the same corner assignments (and overwrite
            // order, relevant only for N==1) as the serial code.
            idx_t matId = DEFAULT_MAT_ID;
            if (gx == 0 && gy == 0) matId = INFLOW_MAT_ID;
            if (gx == 0 && gy == last) matId = OUTFLOW_MAT_ID;
            if (gx == last && gy == 0) matId = OUTFLOW_MAT_ID;
            if (gx == last && gy == last) matId = INFLOW_MAT_ID;
            W.coeff[li] = materials[matId].transfer_coeff;
            W.extFlow[li] = materials[matId].external_flow;

            bool boundary = false;
            for (const auto& off : offsets) {
                const int ngx = gx + off[0];
                const int ngy = gy + off[1];
                if (ngx < 0 || ngx >= N || ngy < 0 || ngy >= N) continue;
                W.connFlux.push_back(1.0);  // serial code uses flux 1.0
                if (isLocal(ngx, ngy)) {
                    W.neighIdx.push_back(localIndexOf(ngx, ngy));
                } else {
                    boundary = true;
                    const int64_t g = static_cast<int64_t>(ngx) * N + ngy;
                    W.neighIdx.push_back(-1 - ghostSlotOf[g]);
                    sendByOwner[ownerRankOf(ngx, ngy)].push_back(li);
                }
            }
            (boundary ? W.boundaryItems : W.interiorItems).push_back(li);
        }
    }
    W.neighStart[W.nlocal] = static_cast<int>(W.neighIdx.size());

    // Communication pairs (persistent requests fixed to stable buffers).
    {
        std::map<int, CommPair> byRank;
        for (auto& kv : sendByOwner) {
            auto& vec = kv.second;
            std::sort(vec.begin(), vec.end());
            vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
            byRank[kv.first].rank = kv.first;
            byRank[kv.first].sendLocal = std::move(vec);
        }
        for (const auto& kv : recvByOwner) byRank[kv.first].rank = kv.first;

        constexpr int kTag = 777;
        for (auto& kv : byRank) {
            CommPair cp = std::move(kv.second);
            const int dest = cp.rank;
            auto rit = recvByOwner.find(dest);
            const int recvCount = (rit == recvByOwner.end() ? 0 : rit->second.second);
            const int recvStart = (rit == recvByOwner.end() ? 0 : rit->second.first);
            const int sendCount = static_cast<int>(cp.sendLocal.size());
            if (sendCount > 0) {
                cp.sendBuf.resize(static_cast<size_t>(sendCount));
                MPI_Send_init(cp.sendBuf.data(), sendCount, MPI_DOUBLE, dest, kTag,
                              cart, &cp.sendReq);
            }
            if (recvCount > 0) {
                MPI_Recv_init(W.ghostEnergy.data() + recvStart, recvCount, MPI_DOUBLE,
                              dest, kTag, cart, &cp.recvReq);
            }
            if (cp.sendReq != MPI_REQUEST_NULL) W.commReqs.push_back(cp.sendReq);
            if (cp.recvReq != MPI_REQUEST_NULL) W.commReqs.push_back(cp.recvReq);
            W.comms.push_back(std::move(cp));
        }
    }

    // ---- Simulation ---------------------------------------------------------
    MPI_Barrier(cart);
    const auto tStart = std::chrono::high_resolution_clock::now();

    int curBuf = 0;
    const int* neighStart = W.neighStart.data();
    const int* neighIdx = W.neighIdx.data();
    const double* connFlux = W.connFlux.data();
    const double* coeffArr = W.coeff.data();
    const double* extArr = W.extFlow.data();
    const double* ghostArr = W.ghostEnergy.data();

    // Per-element arithmetic is identical to the serial code (same operand
    // order, same neighbour order), giving bitwise-identical results.
    auto computeOne = [&]<bool kInterior>(const int li, const double* curE,
                                          double* nextE, double* fluxArr) {
        const double curEnergy = curE[li];
        const double coeff = coeffArr[li];
        val_t total_flux = extArr[li];
        const int begin = neighStart[li];
        const int end = neighStart[li + 1];
        for (int k = begin; k < end; ++k) {
            double neighborEnergy;
            if constexpr (kInterior) {
                neighborEnergy = curE[neighIdx[k]];
            } else {
                const int nidx = neighIdx[k];
                neighborEnergy = (nidx >= 0) ? curE[nidx] : ghostArr[-1 - nidx];
            }
            total_flux += (neighborEnergy - curEnergy) * coeff * connFlux[k] * 0.25;
        }
        nextE[li] = curEnergy + total_flux;
        fluxArr[li] += std::abs(total_flux);
    };

    for (int iter = 0; iter < n_iters; ++iter) {
        double* curE = W.energy[curBuf].data();
        double* nextE = W.energy[curBuf ^ 1].data();
        double* fluxArr = W.totalFlux.data();

        // Pack and launch halo exchanges, then compute the interior while
        // the ghost energies are in flight.
        if (!W.commReqs.empty()) {
            for (auto& cp : W.comms) {
                const size_t cnt = cp.sendLocal.size();
                for (size_t j = 0; j < cnt; ++j)
                    cp.sendBuf[j] = curE[cp.sendLocal[j]];
            }
            MPI_Startall(static_cast<int>(W.commReqs.size()), W.commReqs.data());
        }

        for (const int li : W.interiorItems)
            computeOne.template operator()<true>(li, curE, nextE, fluxArr);

        if (!W.commReqs.empty())
            MPI_Waitall(static_cast<int>(W.commReqs.size()), W.commReqs.data(),
                        MPI_STATUSES_IGNORE);

        for (const int li : W.boundaryItems)
            computeOne.template operator()<false>(li, curE, nextE, fluxArr);

        ghostArr = W.ghostEnergy.data();  // (address never changes; explicit)
        curBuf ^= 1;
    }

    MPI_Barrier(cart);
    const auto tEnd = std::chrono::high_resolution_clock::now();
    const long local_duration_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(tEnd - tStart).count();
    long duration_ms = 0;
    MPI_Reduce(&local_duration_ms, &duration_ms, 1, MPI_LONG, MPI_MAX, 0, cart);

    const double* finalEnergy = W.energy[curBuf].data();

    // ---- Global hash (XOR of per-element contributions, as in serial) -----
    uint64_t localHash = 0;
    for (int lx = 0; lx < W.nx; ++lx) {
        const uint64_t gx = static_cast<uint64_t>(W.xs + lx);
        for (int ly = 0; ly < W.ny; ++ly) {
            const int li = lx * W.ny + ly;
            const uint64_t i = gx * static_cast<uint64_t>(N) + static_cast<uint64_t>(W.ys + ly);
            uint64_t eVal, fVal;
            std::memcpy(&eVal, &finalEnergy[li], sizeof(double));
            std::memcpy(&fVal, &W.totalFlux[li], sizeof(double));
            localHash ^= (eVal + i) * 0x9e3779b97f4a7c15ULL;
            localHash ^= (fVal + i) * 0xbf58476d1ce4e5b9ULL;
        }
    }
    std::vector<uint64_t> allHashes(static_cast<size_t>(P), 0);
    MPI_Gather(&localHash, 1, MPI_UINT64_T, allHashes.data(), 1, MPI_UINT64_T, 0, cart);

    if (isRoot) {
        const int n_measured_iters = std::max(n_iters - 1, 1);
        const double time_per_iter =
            static_cast<double>(duration_ms) / n_measured_iters;
        const double giga_elems_per_sec =
            (n_measured_iters * static_cast<double>(n_elems)) /
            (duration_ms / 1000.0) / 1e9;
        const double gflops = giga_elems_per_sec * 22.0;
        printf("Computation time: %ld ms\n", duration_ms);
        printf("Performance:\n");
        printf("  Time per iteration: %.4f ms\n", time_per_iter);
        printf("  Elements/sec: %.4f GigaElements/s\n", giga_elems_per_sec);
        printf("  Performance: %.4f GFLOPS\n", gflops);
        uint64_t h = 0;
        for (const uint64_t v : allHashes) h ^= v;
        printf("  Result hash: %016" PRIx64 "\n", h);
        printf("\n");
        fflush(stdout);
    }

    // ---- Gather full results on the root (only when needed) ----------------
    // Gatherv delivers whole blocks in rank order; the root then permutes
    // each block into global element order.
    if (printResults || validate) {
        std::vector<int> counts(static_cast<size_t>(P), 0);
        MPI_Allgather(&W.nlocal, 1, MPI_INT, counts.data(), 1, MPI_INT, cart);
        std::vector<int> displs(static_cast<size_t>(P), 0);
        for (int i = 1; i < P; ++i)
            displs[i] = displs[i - 1] + counts[i - 1];

        std::vector<double> globalEnergy;
        std::vector<double> globalFlux;
        double* recvE = nullptr;
        double* recvF = nullptr;
        if (isRoot) {
            globalEnergy.resize(n_elems);
            recvE = globalEnergy.data();
            if (validate) {
                globalFlux.resize(n_elems);
                recvF = globalFlux.data();
            }
        }
        MPI_Gatherv(finalEnergy, W.nlocal, MPI_DOUBLE, recvE, counts.data(),
                    displs.data(), MPI_DOUBLE, 0, cart);
        if (validate) {
            MPI_Gatherv(W.totalFlux.data(), W.nlocal, MPI_DOUBLE, recvF,
                        counts.data(), displs.data(), MPI_DOUBLE, 0, cart);
        }

        if (isRoot) {
            auto blocksToGlobal = [&](std::vector<double>& blockData) {
                std::vector<double> ordered(n_elems);
                for (int src = 0; src < P; ++src) {
                    int sc[2] = {0, 0};
                    MPI_Cart_coords(cart, src, 2, sc);
                    const int sx = stripStart(N, dims[0], sc[0]);
                    const int sy = stripStart(N, dims[1], sc[1]);
                    const int snx = stripSize(N, dims[0], sc[0]);
                    const int sny = stripSize(N, dims[1], sc[1]);
                    const double* srcPtr = blockData.data() + displs[src];
                    for (int lx = 0; lx < snx; ++lx)
                        std::memcpy(&ordered[static_cast<size_t>(sx + lx) * N + sy],
                                    srcPtr + static_cast<size_t>(lx) * sny,
                                    static_cast<size_t>(sny) * sizeof(double));
                }
                blockData = std::move(ordered);
            };
            blocksToGlobal(globalEnergy);
            if (validate) blocksToGlobal(globalFlux);
        }

        if (isRoot && printResults) print_results(globalEnergy, "ElementEnergy");

        if (isRoot && validate) {
            val_t energy_sum = 0.0;
            val_t flux_sum = 0.0;
            val_t energy_max = std::numeric_limits<val_t>::lowest();
            val_t energy_min = std::numeric_limits<val_t>::max();
            for (size_t i = 0; i < n_elems; ++i) {
                energy_sum += globalEnergy[i];
                flux_sum += globalFlux[i];
                energy_max = std::max(globalEnergy[i], energy_max);
                energy_min = std::min(globalEnergy[i], energy_min);
            }
            printf("Validation results:\n");
            printf("  Energy sum: %.12f\n", energy_sum);
            printf("  Flux sum: %.2f\n", flux_sum);
            printf("  Energy range: [%.6f, %.6f]\n", energy_min, energy_max);
            constexpr val_t energy_epsilon = 1e-8;
            if (!std::isfinite(energy_sum)) {
                printf("  ERROR: Energy sum is not finite\n");
                exitCode = 1;
            } else {
                if (std::abs(energy_sum) > energy_epsilon)
                    printf("  WARNING: Energy sum diverged from 0 (expected conservation)\n");
                if (!std::isfinite(flux_sum)) {
                    printf("  ERROR: Flux sum is not finite\n");
                    exitCode = 1;
                } else if (!std::isfinite(energy_max) || !std::isfinite(energy_min)) {
                    printf("  ERROR: Energy extrema are not finite\n");
                    exitCode = 1;
                } else {
                    printf("  Validation: PASSED\n");
                }
            }
            fflush(stdout);
        }
        MPI_Bcast(&exitCode, 1, MPI_INT, 0, cart);
    }

    for (auto& cp : W.comms) {
        if (cp.sendReq != MPI_REQUEST_NULL) MPI_Request_free(&cp.sendReq);
        if (cp.recvReq != MPI_REQUEST_NULL) MPI_Request_free(&cp.recvReq);
    }
    MPI_Comm_free(&cart);
    MPI_Finalize();
    return exitCode;
}
