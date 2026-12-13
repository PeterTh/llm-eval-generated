// Hybrid MPI + OpenMP + CUDA blocked Cholesky decomposition.
//
// Parallelization strategy (right-looking blocked Cholesky, 2-D tile k loop):
//   * Block size NB=128. Matrix is partitioned into block rows, distributed
//     block-cyclically over MPI ranks (block b -> rank b % P), which balances
//     the trailing-update work of early/late block rows.
//   * Each rank keeps only its local block rows, resident on its own GPU
//     (device = rank % numDevices) for the whole factorization: no repeated
//     host<->device transfer of the trailing matrix.
//   * MPI: per step the diagonal-block owner factors the NB x NB diagonal
//     block and broadcasts it; after a local (OpenMP) triangular solve of the
//     panel rows it owns, the factored panel column is Allgatherv'ed and
//     reordered to global row order on every rank.
//   * OpenMP: panel triangular solve (independent rows) on the host, plus
//     upper-triangular zeroing and the (rank-0) validation.
//   * CUDA: initial A = B*B^T generation for the local rows (one thread per
//     element, sequential-k summation, identical B stream per rank via the
//     original seed-42 rand_r sequence) and the dominant trailing SYRK
//     update A_ij -= L_ik * L_jk^T (one thread per (i,j) element).
// Semantics/output of the original sequential program are preserved:
// same CLI, same generated matrix, same printing (rank 0 only), same
// validation criterion, upper triangle zeroed in L.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <stdlib.h>

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>

#include "../common/results_output.hpp"

#define CUDA_CHECK(expr)                                                          \
    do {                                                                          \
        cudaError_t _e = (expr);                                                  \
        if (_e != cudaSuccess) {                                                  \
            fprintf(stderr, "[rank %d] CUDA error %s at %s:%d\n", rank,           \
                    cudaGetErrorString(_e), __FILE__, __LINE__);                  \
            MPI_Abort(MPI_COMM_WORLD, 1);                                         \
        }                                                                         \
    } while (0)

// ---------------------------------------------------------------- kernels --
// A_local[s] -= sum_t Panel[i][t] * Panel[j][t]  for trailing (i >= j) pairs.
__global__ void trailingUpdateKernel(double* __restrict__ A,
                                     const double* __restrict__ panel,
                                     const int* __restrict__ rowMap,
                                     int trailSlot0, int numTrail,
                                     int k0, int nb, int n, int width) {
    const int tj = blockIdx.x * blockDim.x + threadIdx.x;   // trailing col idx
    const int ti = blockIdx.y * blockDim.y + threadIdx.y;   // trailing row idx
    if (ti >= numTrail || tj >= width) return;
    const int i = rowMap[trailSlot0 + ti];
    const int j = k0 + nb + tj;
    if (j > i) return;
    const double* pi = panel + (size_t)(i - k0) * nb;
    const double* pj = panel + (size_t)(j - k0) * nb;
    double sum = 0.0;
    #pragma unroll 8
    for (int t = 0; t < nb; ++t) sum += pi[t] * pj[t];
    A[(size_t)(trailSlot0 + ti) * n + j] -= sum;
}

// A_local[s][j] = sum_k B[i][k]*B[j][k] (+ n on diagonal), i local, j global.
__global__ void generateRowsKernel(double* __restrict__ A,
                                   const double* __restrict__ B,
                                   const int* __restrict__ rowMap,
                                   int localRows, int n) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int s = blockIdx.y * blockDim.y + threadIdx.y;
    if (s >= localRows || j >= n) return;
    const int i = rowMap[s];
    const double* bi = B + (size_t)i * n;
    const double* bj = B + (size_t)j * n;
    double sum = 0.0;
    #pragma unroll 8
    for (int k = 0; k < n; ++k) sum += bi[k] * bj[k];
    if (i == j) sum += (double)n;
    A[(size_t)s * n + j] = sum;
}

// Cap OpenMP team size for small/memory-bound regions: spawning up to
// omp_get_max_threads() (hundreds on large nodes) per panel step costs far
// more than the panel work itself and starves MPI ranks sharing the node.
static inline int threadsFor(long workItems, int cap, long perThread) {
    long t = omp_get_max_threads();
    t = std::min<long>(t, cap);
    t = std::min<long>(t, std::max(1L, workItems / std::max(1L, perThread)));
    return (int)t;
}

static void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Matrix size (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int main(int argc, char** argv) {
    // Hybrid MPI/OpenMP: idle OpenMP workers must not spin-starve MPI/CUDA.
    setenv("GOMP_SPINCOUNT", "1000", 0);
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const int P = size;

    size_t n = 512;
    bool validate = false;
    bool printResults = false;
    bool help = false, bad = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n = (size_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            help = true;
        } else {
            bad = true;
        }
    }
    if (rank == 0 && (help || bad)) {
        if (bad) printf("Unknown option\n");
        printUsage(argv[0]);
        fflush(stdout);
    }
    if (help || bad) { MPI_Finalize(); return bad ? 1 : 0; }
    if (n == 0) {
        if (rank == 0) printf("Error: invalid matrix size 0\n");
        MPI_Finalize(); return 1;
    }

    if (rank == 0) {
        printf("Cholesky Decomposition Benchmark\n");
        printf("Matrix size: %zu x %zu\n", n, n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        fflush(stdout);
    }

    const int ni = (int)n;
    const int NB = 128;
    const int numBlocks = (ni + NB - 1) / NB;
    auto blockSize = [&](int b) { return std::min(NB, ni - b * NB); };
    auto blockOwner = [&](int b) { return b % P; };

    // Local block-cyclic block rows for this rank.
    std::vector<int> localBlocks;
    for (int b = 0; b < numBlocks; ++b)
        if (blockOwner(b) == rank) localBlocks.push_back(b);
    std::vector<int> blockSlotStart(numBlocks, -1);
    std::vector<int> rowMap;
    for (int b : localBlocks) {
        blockSlotStart[b] = (int)rowMap.size();
        for (int r = 0; r < blockSize(b); ++r) rowMap.push_back(b * NB + r);
    }
    const int localRows = (int)rowMap.size();
    auto panelRowsForRank = [&](int r, int kb) {
        int c = 0;
        for (int b = kb; b < numBlocks; ++b)
            if (blockOwner(b) == r) c += blockSize(b);
        return c;
    };
    // First local slot whose global row is in block >= kb (panel), or localRows.
    auto slotOfBlock = [&](int kb) {
        auto it = std::lower_bound(localBlocks.begin(), localBlocks.end(), kb);
        return (it == localBlocks.end()) ? localRows : blockSlotStart[*it];
    };

    // ---- GPU setup: one device per MPI rank (round-robin). ----
    int numDev = 0;
    CUDA_CHECK(cudaGetDeviceCount(&numDev));
    if (numDev == 0) { fprintf(stderr, "No CUDA device\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
    CUDA_CHECK(cudaSetDevice(rank % numDev));

    double* dA = nullptr;      // local rows x n (persistent)
    double* dB = nullptr;      // full B during generation only
    double* dPanel = nullptr;  // factored panel (n-k0) x NB
    double* dPanelLocal = nullptr;
    int* dRowMap = nullptr;
    const size_t aElems = std::max<size_t>((size_t)std::max(localRows, 1) * n, 1);
    CUDA_CHECK(cudaMalloc(&dA, aElems * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dPanel, (size_t)n * NB * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dPanelLocal, (size_t)n * NB * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dRowMap, (size_t)std::max(localRows, 1) * sizeof(int)));
    if (localRows > 0)
        CUDA_CHECK(cudaMemcpy(dRowMap, rowMap.data(),
                              (size_t)localRows * sizeof(int), cudaMemcpyHostToDevice));

    // ---- Generate A = B*B^T + nI for local rows (identical B via seed 42). ----
    if (rank == 0) { printf("Generating positive definite matrix...\n"); fflush(stdout); }
    {
        std::vector<double> B(n * n);
        unsigned int seed = 42;
        for (size_t i = 0; i < n * n; ++i)
            B[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
        CUDA_CHECK(cudaMalloc(&dB, n * n * sizeof(double)));
        CUDA_CHECK(cudaMemcpy(dB, B.data(), n * n * sizeof(double),
                              cudaMemcpyHostToDevice));
    }  // B host copy freed here
    if (localRows > 0) {
        dim3 blk(16, 16), grd((ni + 15) / 16, (localRows + 15) / 16);
        generateRowsKernel<<<grd, blk>>>(dA, dB, dRowMap, localRows, ni);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaFree(dB)); dB = nullptr;

    std::vector<double> localOrig;  // local rows of A before factorization
    if (validate && localRows > 0) {
        localOrig.assign((size_t)localRows * n, 0.0);
        CUDA_CHECK(cudaMemcpy(localOrig.data(), dA,
                              (size_t)localRows * n * sizeof(double),
                              cudaMemcpyDeviceToHost));
    }

    if (rank == 0) { printf("Computing Cholesky decomposition...\n"); fflush(stdout); }
    // Warm up the trailing-update kernel so module load is not timed.
    trailingUpdateKernel<<<1, 1>>>(dA, dPanel, dRowMap, 0, 0, 0, NB, ni, 0);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    bool failed = false;
    std::vector<double> diagBuf((size_t)NB * NB);
    std::vector<int> recvCounts(P), recvDispls(P);

    for (int kb = 0; kb < numBlocks && !failed; ++kb) {
        const int k0 = kb * NB;
        const int nb = blockSize(kb);
        const int panelSlot0 = slotOfBlock(kb);
        const int localPanelRows = localRows - panelSlot0;

        std::vector<double> localPanel((size_t)std::max(localPanelRows, 0) * nb);
        if (localPanelRows > 0)
            CUDA_CHECK(cudaMemcpy2D(localPanel.data(), (size_t)nb * sizeof(double),
                                    dA + (size_t)panelSlot0 * n + k0,
                                    (size_t)n * sizeof(double),
                                    (size_t)nb * sizeof(double), localPanelRows,
                                    cudaMemcpyDeviceToHost));

        const int diagOwner = blockOwner(kb);
        int diagErr = 0;
        if (rank == diagOwner) {
            // Factor diagonal block in place (lower, row-major stride nb).
            for (int i = 0; i < nb && !diagErr; ++i) {
                for (int j = 0; j <= i; ++j) {
                    double sum = 0.0;
                    for (int k = 0; k < j; ++k)
                        sum += localPanel[(size_t)i * nb + k] * localPanel[(size_t)j * nb + k];
                    if (i == j) {
                        double val = localPanel[(size_t)i * nb + i] - sum;
                        if (val <= 0.0) {
                            printf("Error: Matrix is not positive definite at diagonal element %zu\n",
                                   (size_t)(k0 + i));
                            diagErr = 1;
                        } else {
                            localPanel[(size_t)i * nb + i] = sqrt(val);
                        }
                    } else {
                        localPanel[(size_t)i * nb + j] =
                            (localPanel[(size_t)i * nb + j] - sum) / localPanel[(size_t)j * nb + j];
                    }
                }
            }
            if (!diagErr)
                memcpy(diagBuf.data(), localPanel.data(), (size_t)nb * nb * sizeof(double));
            fflush(stdout);
        }
        MPI_Bcast(&diagErr, 1, MPI_INT, diagOwner, MPI_COMM_WORLD);
        if (diagErr) { failed = true; break; }
        MPI_Bcast(diagBuf.data(), nb * nb, MPI_DOUBLE, diagOwner, MPI_COMM_WORLD);

        // OpenMP triangular solve of owned panel rows below the diagonal block:
        // L_ij = (A_ij - sum_{t<j} L_it * L_jt) / L_jj   (rows independent).
        const int row0 = (rank == diagOwner) ? nb : 0;
        const int solveRows = localPanelRows - row0;
        const int nThr = threadsFor(solveRows, 32, 16);
        #pragma omp parallel for schedule(static) num_threads(nThr)
        for (int r = 0; r < solveRows; ++r) {
            double* p = &localPanel[(size_t)(row0 + r) * nb];
            for (int j = 0; j < nb; ++j) {
                double sum = 0.0;
                const double* dj = &diagBuf[(size_t)j * nb];
                for (int t = 0; t < j; ++t) sum += p[t] * dj[t];
                p[j] = (p[j] - sum) / dj[j];
            }
        }

        // Allgather factored panel rows, then reorder segments to global rows.
        int disp = 0;
        for (int r = 0; r < P; ++r) {
            recvCounts[r] = panelRowsForRank(r, kb) * nb;
            recvDispls[r] = disp;
            disp += recvCounts[r];
        }
        std::vector<double> panelByRank((size_t)disp);
        MPI_Allgatherv(localPanel.data(), localPanelRows * nb, MPI_DOUBLE,
                       panelByRank.data(), recvCounts.data(), recvDispls.data(),
                       MPI_DOUBLE, MPI_COMM_WORLD);
        std::vector<double> panelGlobal((size_t)(ni - k0) * nb);
        for (int r = 0; r < P; ++r) {
            size_t src = (size_t)recvDispls[r];
            for (int b = kb; b < numBlocks; ++b) {
                if (blockOwner(b) != r) continue;
                for (int k = 0; k < blockSize(b); ++k) {
                    const int g = b * NB + k;
                    memcpy(&panelGlobal[(size_t)(g - k0) * nb], &panelByRank[src],
                           (size_t)nb * sizeof(double));
                    src += (size_t)nb;
                }
            }
        }

        // Persist factored panel rows into the local GPU matrix.
        if (localPanelRows > 0) {
            CUDA_CHECK(cudaMemcpy(dPanelLocal, localPanel.data(),
                                  (size_t)localPanelRows * nb * sizeof(double),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy2D(dA + (size_t)panelSlot0 * n + k0,
                                    (size_t)n * sizeof(double), dPanelLocal,
                                    (size_t)nb * sizeof(double),
                                    (size_t)nb * sizeof(double), localPanelRows,
                                    cudaMemcpyDeviceToDevice));
        }

        // CUDA trailing update of local rows in blocks > kb.
        const int trailSlot0 = slotOfBlock(kb + 1);
        const int numTrail = localRows - trailSlot0;
        const int width = ni - (k0 + nb);
        if (numTrail > 0 && width > 0) {
            CUDA_CHECK(cudaMemcpy(dPanel, panelGlobal.data(),
                                  (size_t)(ni - k0) * nb * sizeof(double),
                                  cudaMemcpyHostToDevice));
            dim3 blk(16, 16), grd((width + 15) / 16, (numTrail + 15) / 16);
            trailingUpdateKernel<<<grd, blk>>>(dA, dPanel, dRowMap, trailSlot0,
                                               numTrail, k0, nb, ni, width);
            CUDA_CHECK(cudaGetLastError());
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    double localSec = std::chrono::duration<double>(end - start).count();
    double maxSec = localSec;
    MPI_Reduce(&localSec, &maxSec, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (failed) {
        CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dPanel));
        CUDA_CHECK(cudaFree(dPanelLocal)); CUDA_CHECK(cudaFree(dRowMap));
        MPI_Finalize();
        return 1;
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    long durationMs = (long)(maxSec * 1000.0);

    if (rank == 0) {
        printf("Computation time: %ld ms\n", durationMs);
        double ops = (double)n * n * n / 3.0;
        double gflops = (maxSec > 0.0) ? ops / maxSec / 1e9 : 0.0;
        printf("Performance: %.3f GFLOPS\n", gflops);
        fflush(stdout);
    }

    // Download local L rows and zero the upper triangle (original semantics).
    std::vector<double> localL((size_t)std::max(localRows, 0) * n, 0.0);
    if (localRows > 0)
        CUDA_CHECK(cudaMemcpy(localL.data(), dA,
                              (size_t)localRows * n * sizeof(double),
                              cudaMemcpyDeviceToHost));
    const int zThr = threadsFor(localRows, 32, 64);
    #pragma omp parallel for schedule(static) num_threads(zThr)
    for (int s = 0; s < localRows; ++s) {
        double* row = &localL[(size_t)s * n];
        for (int j = rowMap[s] + 1; j < ni; ++j) row[j] = 0.0;
    }

    int exitCode = 0;
    if ((printResults || validate) && rank == 0) {
        // Assemble full L (and A_orig) in global order for rank 0.
        std::vector<double> fullL(n * n, 0.0), fullOrig;
        if (validate) fullOrig.assign(n * n, 0.0);
        // Rank 0's own rows.
        for (int s = 0; s < localRows; ++s) {
            memcpy(&fullL[(size_t)rowMap[s] * n], &localL[(size_t)s * n],
                   n * sizeof(double));
            if (validate)
                memcpy(&fullOrig[(size_t)rowMap[s] * n], &localOrig[(size_t)s * n],
                       n * sizeof(double));
        }
        for (int r = 1; r < P; ++r) {
            // Rows owned by r, in ascending order (its local slot order).
            std::vector<int> rowsR;
            for (int b = 0; b < numBlocks; ++b)
                if (blockOwner(b) == r)
                    for (int k = 0; k < blockSize(b); ++k) rowsR.push_back(b * NB + k);
            if (!rowsR.empty()) {
                std::vector<double> buf((size_t)rowsR.size() * n);
                MPI_Recv(buf.data(), (int)buf.size(), MPI_DOUBLE, r, 11,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                for (size_t s = 0; s < rowsR.size(); ++s)
                    memcpy(&fullL[(size_t)rowsR[s] * n], &buf[s * n], n * sizeof(double));
                if (validate) {
                    std::vector<double> bufo((size_t)rowsR.size() * n);
                    MPI_Recv(bufo.data(), (int)bufo.size(), MPI_DOUBLE, r, 12,
                             MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    for (size_t s = 0; s < rowsR.size(); ++s)
                        memcpy(&fullOrig[(size_t)rowsR[s] * n], &bufo[s * n],
                               n * sizeof(double));
                }
            }
        }
        if (printResults) print_results(fullL, "CholeskyL");

        if (validate) {
            printf("Validating result...\n");
            double maxError = 0.0, relError = 0.0;
            #pragma omp parallel for reduction(max:maxError, relError) schedule(static)
            for (int i = 0; i < ni; ++i) {
                const double* Li = &fullL[(size_t)i * n];
                for (int j = 0; j < ni; ++j) {
                    const double* Lj = &fullL[(size_t)j * n];
                    double sum = 0.0;
                    for (int k = 0; k < ni; ++k) sum += Li[k] * Lj[k];
                    double orig = fullOrig[(size_t)i * n + j];
                    double err = fabs(sum - orig);
                    maxError = std::max(maxError, err);
                    relError = std::max(relError, err / (fabs(orig) + 1e-10));
                }
            }
            printf("Max absolute error: %.10e\n", maxError);
            printf("Max relative error: %.10e\n", relError);
            if (relError > 1e-6) {
                printf("Validation failed: relative error too large\n");
                printf("Validation: FAILED\n");
                exitCode = 1;
            } else {
                printf("Validation: PASSED\n");
            }
            fflush(stdout);
        }
    } else if (printResults || validate) {
        // Non-zero ranks send their rows to rank 0 (tags 11=L, 12=A_orig).
        if (localRows > 0) {
            MPI_Send(localL.data(), (int)localL.size(), MPI_DOUBLE, 0, 11,
                     MPI_COMM_WORLD);
            if (validate)
                MPI_Send(localOrig.data(), (int)localOrig.size(), MPI_DOUBLE, 0, 12,
                         MPI_COMM_WORLD);
        }
    }

    CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dPanel));
    CUDA_CHECK(cudaFree(dPanelLocal)); CUDA_CHECK(cudaFree(dRowMap));
    MPI_Finalize();
    return exitCode;
}
