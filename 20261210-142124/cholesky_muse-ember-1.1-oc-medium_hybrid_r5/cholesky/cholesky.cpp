// Hybrid MPI + OpenMP + CUDA blocked Cholesky (right-looking, panelised).
//
// Decomposition of the SPD matrix into L*L^T (lower triangular L), with the
// same semantics / result as the original sequential code:
//
//  * MPI:   block-row (panel-aligned) distribution of the matrix over ranks.
//           Per panel each rank broadcasts through collectives only the
//           small factored diagonal block L11 (nb*nb) and all-gathers its
//           strip of the panel below the diagonal, L21.  Communication is
//           O(n^2) in total versus O(n^3) compute.
//  * CUDA:  one GPU per rank (rank % deviceCount).  Every rank keeps its
//           row slab resident on its GPU and performs, per panel, the
//           triangular solve (TRSM) for its L21 strip and the trailing
//           symmetric rank-k update (SYRK) of its slab entirely on device;
//           the diagonal-panel factorisation also runs on device.
//  * OpenMP: host generation of A = B*B^T (+ n*I) -- each output element is
//           accumulated in increasing k, exactly as in the original code --
//           and the (rank-0) validation, where rows are independent.
//
// The random matrix B is produced with the identical rand_r(seed=42)
// sequence as the original code, so the input matrix is bit-identical.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include <mpi.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <cuda_runtime.h>

#include "../common/results_output.hpp"

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t _e = (expr);                                               \
        if (_e != cudaSuccess) {                                               \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__,           \
                         __LINE__, cudaGetErrorString(_e));                   \
            std::fflush(stderr);                                               \
            MPI_Abort(MPI_COMM_WORLD, 1);                                      \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// Device kernels
// ---------------------------------------------------------------------------

// Factor one diagonal panel in place: A is the owner's whole row slab
// (row-major, leading dimension n); the panel sits at local rows
// [rowOff, rowOff+nb), columns [col0, col0+nb).  One block, one thread per
// panel row; column j is finished (with a block sync) before column j+1.
// Each dot product is accumulated in increasing k, as in the original code.
__global__ void factorPanelKernel(double* __restrict__ A, int n, int rowOff,
                                  int col0, int nb, int* __restrict__ errFlag) {
    const int tid = threadIdx.x;
    for (int j = 0; j < nb; ++j) {
        if (tid == j) {
            const int gj = col0 + j;
            double sum = 0.0;
            for (int k = 0; k < j; ++k) {
                const double v = A[(size_t)(rowOff + j) * n + col0 + k];
                sum += v * v;
            }
            const double val = A[(size_t)(rowOff + j) * n + gj] - sum;
            if (val <= 0.0) {
                if (errFlag) *errFlag = gj + 1;
                A[(size_t)(rowOff + j) * n + gj] = 0.0;
            } else {
                A[(size_t)(rowOff + j) * n + gj] = sqrt(val);
            }
        }
        __syncthreads();
        if (tid > j && tid < nb) {
            double sum = 0.0;
            for (int k = 0; k < j; ++k) {
                sum += A[(size_t)(rowOff + tid) * n + col0 + k] *
                       A[(size_t)(rowOff + j) * n + col0 + k];
            }
            A[(size_t)(rowOff + tid) * n + col0 + j] =
                (A[(size_t)(rowOff + tid) * n + col0 + j] - sum) /
                A[(size_t)(rowOff + j) * n + col0 + j];
        }
        __syncthreads();
    }
    (void)n;
}

// Triangular solve for this rank's strip below the panel, in place:
//   L21 * L11^T = A21   (rows [rowLo, rowHi) of the local slab,
//                        global rows, panel columns [col0, col0+nb))
// L11 is the (nb*nb) row-major factored diagonal block on device.
// One thread per row; j and the inner k loop run in increasing order.
__global__ void trsmKernel(double* __restrict__ A, int n, int rowLo,
                           int rowHi, int col0, int nb,
                           const double* __restrict__ L11) {
    // rowLo/rowHi are LOCAL slab row indices.
    const int row = rowLo + (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= rowHi) return;
    double* __restrict__ arow = A + (size_t)row * n + col0;
    for (int j = 0; j < nb; ++j) {
        double sum = 0.0;
        for (int k = 0; k < j; ++k) sum += arow[k] * L11[(size_t)j * nb + k];
        arow[j] = (arow[j] - sum) / L11[(size_t)j * nb + j];
    }
}

// Trailing update (SYRK) of this rank's slab rows:
//   A(i,j) -= sum_k L21(i,k) * L21(j,k),  i in [iBegin, rowHi),
//   j in [col0, i]   (lower triangle only; the strict upper triangle of the
//   trailing block is never read again and is zeroed at the end).
// L21full holds every row >= col0-nb ... i.e. rows [panelStart, n), each of
// width nb, row-major.  Tile size 32x32; the k loop ascends by tiles of 32.
#define TILE 32
__global__ void syrkKernel(double* __restrict__ A, int n, int iBegin,
                           int rowHi, int col0, int nb,
                           const double* __restrict__ L21full,
                           int l21Row0, int aRowOff) {
    // iBegin/rowHi are GLOBAL rows; aRowOff = -(this rank's first global
    // row) converts a global row to its local slab row for A indexing.
    const int ti = TILE * blockIdx.y;           // tile row offset (local i)
    const int tj = TILE * blockIdx.x;           // tile col offset (global j)
    const int iGlob = iBegin + ti + (int)threadIdx.y;
    const int jGlob = col0 + tj + (int)threadIdx.x;
    // Tiles entirely above the diagonal need no work.  This condition is
    // uniform over the block, so returning here is safe.  Per-thread bounds
    // must NOT return early: every thread has to participate in loading the
    // shared tiles below (otherwise exited threads would leave stale
    // shared data that contaminates neighbouring threads' results).
    if ((col0 + tj) > (iBegin + ti + TILE - 1)) return;

    __shared__ double sLi[TILE][TILE];
    __shared__ double sLj[TILE][TILE];
    double acc = 0.0;
    // Clamp loader indices into the valid L21 range; out-of-range threads
    // load (discarded) values but still fill their shared slots.
    const int liRow = min(iGlob, rowHi - 1) - l21Row0;   // row in L21full
    const int ljRow = min(jGlob, n - 1) - l21Row0;
    for (int k0 = 0; k0 < nb; k0 += TILE) {
        const int krem = min(TILE, nb - k0);
        const int kk = (int)threadIdx.x;               // k for Li load
        sLi[threadIdx.y][threadIdx.x] =
            (kk < krem) ? L21full[(size_t)liRow * nb + k0 + kk] : 0.0;
        const int kk2 = (int)threadIdx.y;              // k for Lj load
        sLj[threadIdx.y][threadIdx.x] =
            (kk2 < krem) ? L21full[(size_t)ljRow * nb + k0 + kk2] : 0.0;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < TILE; ++k) acc += sLi[threadIdx.y][k] * sLj[k][threadIdx.x];
        __syncthreads();
    }
    if (iGlob < rowHi && jGlob <= iGlob && jGlob < n)
        A[(size_t)(iGlob + aRowOff) * n + jGlob] -= acc;
}

// Zero the strict upper triangle of a local row slab (rows [0,rowHi),
// columns > global row).  Used once at the end, on device.
__global__ void zeroUpperKernel(double* __restrict__ A, int n, int rowLo,
                                int rowHi) {
    const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = rowHi * n;  // only this rank's slab is addressed below
    (void)total;
    // Linear scan over (row, col) pairs of this slab via block-stride loop.
    // Caller guarantees rowHi <= n; work is O(rows*n) but trivial vs O(n^3).
    // We index pairs by a flattened index over the slab.
    const int rows = rowHi - rowLo;
    const int count = rows * n;
    for (int t = idx; t < count; t += (int)(gridDim.x * blockDim.x)) {
        const int lr = t / n;
        const int c = t - lr * n;
        const int gr = rowLo + lr;
        if (c > gr) A[(size_t)lr * n + c] = 0.0;
    }
}

// ---------------------------------------------------------------------------
// Host helpers (OpenMP / MPI)
// ---------------------------------------------------------------------------

// Generate B exactly as the original code (sequential rand_r, seed 42).
static void generateB(std::vector<double>& B, size_t n) {
    B.assign(n * n, 0.0);
    unsigned int seed = 42;
    for (size_t i = 0; i < n * n; ++i)
        B[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
}

// Compute rows [r0,r1) of A = B*B^T + n*I into a row-major slab.
// Only the lower triangle (j <= i) is computed: A is symmetric, and
// A(i,j) and A(j,i) accumulate the identical products in the identical
// k order, so they are bit-identical; the decomposition below reads only
// the lower triangle, and rank 0 mirrors it when assembling A_orig for
// validation.  Each element's sum runs over k in increasing order
// (identical rounding to the sequential original); rows are independent
// -> OpenMP parallel.
static void generateSlab(const std::vector<double>& B, size_t n, size_t r0,
                         size_t r1, std::vector<double>& slab) {
    slab.assign((r1 - r0) * n, 0.0);
#pragma omp parallel for schedule(static)
    for (size_t li = 0; li < r1 - r0; ++li) {
        const size_t i = r0 + li;
        double* __restrict__ arow = slab.data() + li * n;
        const double* __restrict__ brow = B.data() + i * n;
        for (size_t j = 0; j <= i; ++j) {
            const double* __restrict__ browj = B.data() + j * n;
            double sum = 0.0;
            for (size_t k = 0; k < n; ++k) sum += brow[k] * browj[k];
            arow[j] = sum;
        }
        arow[i] += (double)n;
    }
}

static bool validateCholesky(const std::vector<double>& L,
                             const std::vector<double>& A_orig, size_t n) {
    // Reconstruct L*L^T; (i,j) elements are independent -> OpenMP.
    // Each dot product accumulates over k in increasing order, as before.
    std::vector<double> reconstructed(n * n);
    double maxError = 0.0;
#pragma omp parallel for schedule(static) reduction(max : maxError)
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double sum = 0.0;
            for (size_t k = 0; k < n; ++k)
                sum += L[i * n + k] * L[j * n + k];
            reconstructed[i * n + j] = sum;
        }
    }
    double relError = 0.0;
#pragma omp parallel for schedule(static) reduction(max : maxError, relError)
    for (size_t idx = 0; idx < n * n; ++idx) {
        const double error = fabs(reconstructed[idx] - A_orig[idx]);
        maxError = std::max(maxError, error);
        relError = std::max(relError, error / (fabs(A_orig[idx]) + 1e-10));
    }
    printf("Max absolute error: %.10e\n", maxError);
    printf("Max relative error: %.10e\n", relError);
    if (relError > 1e-6) {
        printf("Validation failed: relative error too large\n");
        return false;
    }
    return true;
}

static void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Matrix size (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    int worldSize = 1, rank = 0;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);
#ifdef _OPENMP
    // Hybrid sizing: share the node's cores between MPI ranks (unless the
    // launcher already chose a thread count) so ranks do not oversubscribe.
    if (!std::getenv("OMP_NUM_THREADS")) {
        unsigned hw = std::thread::hardware_concurrency();
        int perRank = hw > 0 ? std::max(1, (int)hw / worldSize) : 1;
        omp_set_num_threads(perRank);
    }
#endif

    size_t n = 512;
    bool validate = false;
    bool printResults = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n = (size_t)atoi(argv[++i]);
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
    if (n == 0) {
        if (rank == 0) printf("Error: matrix size must be positive\n");
        MPI_Finalize();
        return 1;
    }

    // Panel width: balance panel count against the number of ranks while
    // keeping panels large enough for efficient GPU SYRK work.
    int NB = 128;
    while (NB > 16 &&
           (int)((n + (size_t)NB - 1) / (size_t)NB) < 4 * worldSize)
        NB /= 2;
    if ((int)n < NB) NB = (int)n;

    const int nPanels = (int)((n + (size_t)NB - 1) / (size_t)NB);
    // Panel-aligned contiguous block-row partition (panel counts differ
    // by at most one between ranks).
    const int panelsBase = nPanels / worldSize;
    const int panelsRem = nPanels % worldSize;
    int myPanel0 = rank * panelsBase + std::min(rank, panelsRem);
    int myPanels = panelsBase + (rank < panelsRem ? 1 : 0);
    const size_t rowLo = (size_t)(myPanel0 * NB);
    const size_t rowHi = std::min(n, rowLo + (size_t)(myPanels * NB));
    const size_t myRows = (rank < (int)nPanels && rowLo < n) ? (rowHi - rowLo) : 0;
    // Owner (rank) of panel p: invert the partition above.
    auto panelOwner = [&](int p) {
        // panels of ranks 0..panelsRem-1 have panelsBase+1 panels.
        long long firstBigEnd = (long long)panelsRem * (panelsBase + 1);
        if (p < firstBigEnd)
            return panelsBase + 1 > 0 ? (int)(p / (panelsBase + 1)) : 0;
        long long q = (long long)p - firstBigEnd;
        if (panelsBase == 0) return panelsRem;  // unreachable when valid
        return panelsRem + (int)(q / panelsBase);
    };

    if (rank == 0) {
        printf("Cholesky Decomposition Benchmark\n");
        printf("Matrix size: %zu x %zu\n", n, n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // ---- CUDA device selection: one GPU per MPI rank --------------------
    int devCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&devCount));
    if (devCount <= 0) {
        if (rank == 0) printf("Error: no CUDA device available\n");
        MPI_Finalize();
        return 1;
    }
    const int dev = ((rank % devCount) + devCount) % devCount;
    CUDA_CHECK(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    if (rank == 0)
        printf("Hybrid MPI(%d ranks)+OpenMP+CUDA: GPU %s (rank0 device %d)\n",
               worldSize, prop.name, dev);

    // ---- Generate matrix (identical B; OpenMP slab generation) ----------
    if (rank == 0) printf("Generating positive definite matrix...\n");
    std::vector<double> B(n * n, 0.0);  // sized on every rank for the Bcast
    if (rank == 0) generateB(B, n);
    MPI_Bcast(B.data(), (int)(n * n), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    std::vector<double> slabHost;
    generateSlab(B, n, rowLo, rowHi, slabHost);
    B.clear();
    B.shrink_to_fit();

    // Rank 0 keeps the pristine matrix when validation is requested.
    // (Collective executed by every rank; only rank 0 receives.)
    std::vector<double> A_orig;
    if (validate) {
        if (rank == 0) A_orig.assign(n * n, 0.0);
        std::vector<int> counts(worldSize), displs(worldSize);
        for (int r = 0; r < worldSize; ++r) {
            size_t rl = (size_t)(r * panelsBase + std::min(r, panelsRem)) * (size_t)NB;
            size_t rh = std::min(n, rl + (size_t)((panelsBase + (r < panelsRem ? 1 : 0)) * NB));
            size_t rr = (rl < n) ? (rh - rl) : 0;
            counts[r] = (int)(rr * n);
            displs[r] = (int)(rl * n);
        }
        MPI_Gatherv(slabHost.data(), (int)(myRows * n), MPI_DOUBLE,
                    rank == 0 ? A_orig.data() : nullptr, counts.data(),
                    displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            // Slabs hold only the lower triangle; mirror it (bit-identical,
            // see generateSlab) to obtain the full symmetric A_orig.
#pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; ++i)
                for (size_t j = i + 1; j < n; ++j)
                    A_orig[i * n + j] = A_orig[j * n + i];
        }
    } else {
        MPI_Barrier(MPI_COMM_WORLD);
    }

    // ---- Move slab to this rank's GPU ------------------------------------
    double* dA = nullptr;
    if (myRows > 0)
        CUDA_CHECK(cudaMalloc(&dA, myRows * n * sizeof(double)));
    if (myRows > 0)
        CUDA_CHECK(cudaMemcpy(dA, slabHost.data(), myRows * n * sizeof(double),
                              cudaMemcpyHostToDevice));
    slabHost.clear();
    slabHost.shrink_to_fit();

    double* dL11 = nullptr;    // factored diagonal panel (NB x NB)
    double* dL21 = nullptr;    // gathered panel below diagonal (rows>=panelEnd)
    int* dErr = nullptr;
    CUDA_CHECK(cudaMalloc(&dL11, (size_t)NB * NB * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dL21, n * (size_t)NB * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dErr, sizeof(int)));
    CUDA_CHECK(cudaMemset(dErr, 0, sizeof(int)));

    // Pinned host staging for panel exchanges.
    double *hL11 = nullptr, *hStrip = nullptr, *hL21full = nullptr;
    CUDA_CHECK(cudaMallocHost(&hL11, (size_t)NB * NB * sizeof(double)));
    CUDA_CHECK(cudaMallocHost(&hStrip, n * (size_t)NB * sizeof(double)));
    CUDA_CHECK(cudaMallocHost(&hL21full, n * (size_t)NB * sizeof(double)));

    if (rank == 0) printf("Computing Cholesky decomposition...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const double t0 = MPI_Wtime();

    bool success = true;
    std::vector<int> stripCounts(worldSize), stripDispls(worldSize);

    for (int p = 0; p < nPanels && success; ++p) {
        const int col0 = p * NB;
        const int nb = (int)std::min(n, (size_t)col0 + (size_t)NB) - col0;
        const int panelEnd = col0 + nb;
        const int owner = panelOwner(p);

        // 1) Owner factors the diagonal panel on its GPU.
        if (rank == owner) {
            const int localRowOff = col0 - (int)rowLo;
            factorPanelKernel<<<1, nb>>>(dA, (int)n, localRowOff, col0, nb, dErr);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy2D(
                hL11, (size_t)nb * sizeof(double),
                dA + (size_t)localRowOff * n + col0, n * sizeof(double),
                (size_t)nb * sizeof(double), (size_t)nb,
                cudaMemcpyDeviceToHost));
            int err = 0;
            CUDA_CHECK(cudaMemcpy(&err, dErr, sizeof(int), cudaMemcpyDeviceToHost));
            if (err > 0) {
                printf("Error: Matrix is not positive definite at diagonal element %d\n", err - 1);
                std::fflush(stdout);
                success = false;
            }
        }
        // 2) Broadcast factored L11; every rank stages it on its GPU.
        MPI_Bcast(hL11, nb * nb, MPI_DOUBLE, owner, MPI_COMM_WORLD);
        if (!success) break;
        CUDA_CHECK(cudaMemcpy(dL11, hL11, (size_t)nb * nb * sizeof(double),
                              cudaMemcpyHostToDevice));

        // 3) Local triangular solve: this rank's A21 strip -> L21 strip.
        const int localLo = (int)std::max(rowLo, (size_t)panelEnd);
        const int localHi = (int)rowHi;
        if (rank == 0) { /* counts filled below for every panel */ }
        // Strip sizes (rows below this panel) per rank, for the allgather.
        for (int r = 0; r < worldSize; ++r) {
            size_t rl = (size_t)(r * panelsBase + std::min(r, panelsRem)) * (size_t)NB;
            size_t rh = std::min(n, rl + (size_t)((panelsBase + (r < panelsRem ? 1 : 0)) * NB));
            size_t s = (rh > (size_t)panelEnd) ? (rh - std::max(rl, (size_t)panelEnd)) : 0;
            stripCounts[r] = (int)(s * (size_t)nb);
        }
        int disp = 0;
        for (int r = 0; r < worldSize; ++r) { stripDispls[r] = disp; disp += stripCounts[r]; }
        const int stripRows = localHi > localLo ? localHi - localLo : 0;
        if (stripRows > 0) {
            const int threads = 256;
            const int blocks = (stripRows + threads - 1) / threads;
            const int slabLo = localLo - (int)rowLo;  // local slab indices
            trsmKernel<<<blocks, threads>>>(dA, (int)n, slabLo,
                                            slabLo + stripRows, col0, nb, dL11);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy2D(
                hStrip, (size_t)nb * sizeof(double),
                dA + (size_t)slabLo * n + col0, n * sizeof(double),
                (size_t)nb * sizeof(double), (size_t)stripRows,
                cudaMemcpyDeviceToHost));
        }
        // 4) All-gather the L21 strip (contiguous global rows) to all ranks.
        MPI_Allgatherv(hStrip, stripRows * nb, MPI_DOUBLE, hL21full,
                       stripCounts.data(), stripDispls.data(), MPI_DOUBLE,
                       MPI_COMM_WORLD);
        const int below = (int)n - panelEnd;
        if (below > 0 && stripRows >= 0) {
            CUDA_CHECK(cudaMemcpy(dL21, hL21full,
                                  (size_t)below * nb * sizeof(double),
                                  cudaMemcpyHostToDevice));
        }

        // 5) Trailing SYRK update of this rank's slab on its GPU.
        const int iBegin = std::max((int)rowLo, panelEnd);
        if ((int)rowHi > iBegin && below > 0) {
            const int rowsHere = (int)rowHi - iBegin;
            const int width = (int)n - panelEnd;
            dim3 block(TILE, TILE);
            dim3 grid((width + TILE - 1) / TILE, (rowsHere + TILE - 1) / TILE);
            syrkKernel<<<grid, block>>>(dA, (int)n, iBegin, (int)rowHi,
                                        panelEnd, nb, dL21, panelEnd,
                                        -(int)rowLo);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    }

    if (success) {
        // Zero strict upper triangle of each local slab (as the original).
        if (dA && myRows > 0) {
            const int blocks = std::min(65535, (int)((myRows * n + 255) / 256));
            zeroUpperKernel<<<blocks, 256>>>(dA, (int)n, (int)rowLo, (int)rowHi);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const double t1 = MPI_Wtime();

    if (!success) {
        if (rank == 0) printf("Cholesky decomposition failed\n");
        MPI_Finalize();
        return 1;
    }

    if (rank == 0) {
        const double secs = std::max(t1 - t0, 1e-9);
        const long long ms = (long long)std::llround(secs * 1000.0);
        printf("Computation time: %lld ms\n", ms);
        const double ops = (double)n * (double)n * (double)n / 3.0;
        printf("Performance: %.3f GFLOPS\n", ops / secs / 1e9);
    }

    // ---- Gather result to rank 0 if needed for output/validation ---------
    const bool needFull = (rank == 0) && (printResults || validate);
    if (needFull || validate || printResults) {
        std::vector<double> localFull;
        if (myRows > 0) {
            localFull.assign(myRows * n, 0.0);
            CUDA_CHECK(cudaMemcpy(localFull.data(), dA,
                                  myRows * n * sizeof(double),
                                  cudaMemcpyDeviceToHost));
        }
        std::vector<double> full;
        if (rank == 0) full.assign(n * n, 0.0);
        std::vector<int> counts(worldSize), displs(worldSize);
        for (int r = 0; r < worldSize; ++r) {
            size_t rl = (size_t)(r * panelsBase + std::min(r, panelsRem)) * (size_t)NB;
            size_t rh = std::min(n, rl + (size_t)((panelsBase + (r < panelsRem ? 1 : 0)) * NB));
            size_t rr = (rl < n) ? (rh - rl) : 0;
            counts[r] = (int)(rr * n);
            displs[r] = (int)(rl * n);
        }
        MPI_Gatherv(localFull.data(), (int)(myRows * n), MPI_DOUBLE,
                    rank == 0 ? full.data() : nullptr, counts.data(),
                    displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            if (printResults) print_results(full, "CholeskyL");
            if (validate) {
                printf("Validating result...\n");
                const bool valid = validateCholesky(full, A_orig, n);
                printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
                CUDA_CHECK(cudaFreeHost(hL11));
                CUDA_CHECK(cudaFreeHost(hStrip));
                CUDA_CHECK(cudaFreeHost(hL21full));
                if (dErr) CUDA_CHECK(cudaFree(dErr));
                if (dL11) CUDA_CHECK(cudaFree(dL11));
                if (dL21) CUDA_CHECK(cudaFree(dL21));
                if (dA) CUDA_CHECK(cudaFree(dA));
                MPI_Finalize();
                return valid ? 0 : 1;
            }
        }
    }

    CUDA_CHECK(cudaFreeHost(hL11));
    CUDA_CHECK(cudaFreeHost(hStrip));
    CUDA_CHECK(cudaFreeHost(hL21full));
    if (dErr) CUDA_CHECK(cudaFree(dErr));
    if (dL11) CUDA_CHECK(cudaFree(dL11));
    if (dL21) CUDA_CHECK(cudaFree(dL21));
    if (dA) CUDA_CHECK(cudaFree(dA));
    MPI_Finalize();
    return 0;
}
