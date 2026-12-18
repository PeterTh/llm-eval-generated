#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
#include <mpi.h>

#include "../common/results_output.hpp"

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,    \
                    cudaGetErrorString(err__));                                 \
            MPI_Abort(MPI_COMM_WORLD, 1);                                       \
        }                                                                       \
    } while (0)

template <int NB, int BX, int BY>
__global__ __launch_bounds__(BX * BY) void trailingUpdateKernel(
    double* __restrict__ local,
    const double* __restrict__ panel,
    int n,
    int k,
    int count,
    const int* __restrict__ li,
    const int* __restrict__ gi,
    const int* __restrict__ gj) {
    constexpr int TK = 16;
    constexpr int R = NB / BY;
    constexpr int C = NB / BX;
    constexpr int NTHREADS = BX * BY;

    __shared__ double sA[NB][TK];
    __shared__ double sB[TK][NB + 1];

    const int idx = blockIdx.x;
    if (idx >= count) return;

    const int lir = li[idx];
    const int pi = gi[idx] - k;
    const int pj = gj[idx] - k;
    const int gjv = gj[idx];

    const double* Ab = panel + (size_t)pi * NB * NB;
    const double* Bb = panel + (size_t)pj * NB * NB;
    double* Cb = local + (size_t)lir * NB * n + (size_t)gjv * NB;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * BX + tx;

    double acc[R][C];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < C; ++c) acc[r][c] = 0.0;

    for (int kk = 0; kk < NB; kk += TK) {
        for (int e = tid; e < NB * TK; e += NTHREADS) {
            const int row = e / TK;
            const int col = e % TK;
            sA[row][col] = Ab[row * NB + kk + col];
            sB[col][row] = Bb[row * NB + kk + col];
        }
        __syncthreads();

#pragma unroll
        for (int t = 0; t < TK; ++t) {
            double av[R];
            double bv[C];
#pragma unroll
            for (int r = 0; r < R; ++r) av[r] = sA[ty + r * BY][t];
#pragma unroll
            for (int c = 0; c < C; ++c) bv[c] = sB[t][tx + c * BX];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int c = 0; c < C; ++c) acc[r][c] += av[r] * bv[c];
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int m = ty + r * BY;
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const int nn = tx + c * BX;
            Cb[(size_t)m * n + nn] -= acc[r][c];
        }
    }
}

template <int NB>
__global__ __launch_bounds__(256) void trsmPanelKernel(
    double* __restrict__ local,
    const double* __restrict__ L,
    int n,
    int k,
    int nb,
    int nBelow,
    const int* __restrict__ belowLi) {
    constexpr int WARPS = 8;
    __shared__ double Xs[WARPS][NB];

    const int lane = threadIdx.x & 31;
    const int wi = threadIdx.x >> 5;
    const int task = blockIdx.x * WARPS + wi;
    const int totalTasks = nBelow * nb;
    if (task >= totalTasks) return;

    const int b = task / nb;
    const int row = task % nb;
    const int li = belowLi[b];
    double* X = local + (size_t)li * nb * n + (size_t)k * nb + (size_t)row * n;

    for (int idx = lane; idx < nb; idx += 32) {
        Xs[wi][idx] = X[idx];
    }
    __syncwarp();

    for (int j = 0; j < nb; ++j) {
        double partial = 0.0;
        const double* lj = L + (size_t)j * nb;
        for (int kk = lane; kk < j; kk += 32) {
            partial += Xs[wi][kk] * lj[kk];
        }
        for (int off = 16; off > 0; off >>= 1) {
            partial += __shfl_down_sync(0xffffffffu, partial, off);
        }
        if (lane == 0) {
            Xs[wi][j] = (Xs[wi][j] - partial) / lj[j];
        }
        __syncwarp();
    }

    for (int idx = lane; idx < nb; idx += 32) {
        X[idx] = Xs[wi][idx];
    }
}

// Generate a symmetric positive definite matrix
void generatePositiveDefiniteMatrix(std::vector<double>& A, const size_t n) {
    // Method: Create A = B * B^T where B is random
    // This guarantees A is positive semi-definite
    // Then add identity to make it strictly positive definite

    std::vector<double> B(n * n);
    unsigned int seed = 42;

    // Generate random matrix B (sequential to preserve the exact sequence)
    for (size_t i = 0; i < n * n; ++i) {
        B[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
    }

    // Compute A = B * B^T (tiled for cache reuse, same per-element order)
    const long long T = 16;
#pragma omp parallel for schedule(dynamic) collapse(2)
    for (long long i0 = 0; i0 < (long long)n; i0 += T) {
        for (long long j0 = 0; j0 < (long long)n; j0 += T) {
            const long long iend = std::min(i0 + T, (long long)n);
            const long long jend = std::min(j0 + T, (long long)n);
            for (long long i = i0; i < iend; ++i) {
                const double* Bi = B.data() + (size_t)i * n;
                for (long long j = j0; j < jend; ++j) {
                    const double* Bj = B.data() + (size_t)j * n;
                    double sum = 0.0;
                    for (size_t k = 0; k < n; ++k) {
                        sum += Bi[k] * Bj[k];
                    }
                    A[(size_t)i * n + (size_t)j] = sum;
                }
            }
        }
    }

    // Add diagonal dominance to ensure positive definiteness
    for (size_t i = 0; i < n; ++i) {
        A[i * n + i] += n;
    }
}

bool validateCholesky(const std::vector<double>& L, const std::vector<double>& A_orig, const size_t n) {
    // Validate by computing L * L^T and comparing with original matrix

    std::vector<double> reconstructed(n * n);

    // Compute L * L^T (tiled for cache reuse, same per-element order)
    const long long T = 16;
#pragma omp parallel for schedule(dynamic) collapse(2)
    for (long long i0 = 0; i0 < (long long)n; i0 += T) {
        for (long long j0 = 0; j0 < (long long)n; j0 += T) {
            const long long iend = std::min(i0 + T, (long long)n);
            const long long jend = std::min(j0 + T, (long long)n);
            for (long long i = i0; i < iend; ++i) {
                const double* Li = L.data() + (size_t)i * n;
                for (long long j = j0; j < jend; ++j) {
                    const double* Lj = L.data() + (size_t)j * n;
                    double sum = 0.0;
                    for (size_t k = 0; k < n; ++k) {
                        sum += Li[k] * Lj[k];
                    }
                    reconstructed[(size_t)i * n + (size_t)j] = sum;
                }
            }
        }
    }

    // Compare with original
    double maxError = 0.0;
    double relError = 0.0;

    for (size_t i = 0; i < n * n; ++i) {
        const double error = fabs(reconstructed[i] - A_orig[i]);
        maxError = std::max(maxError, error);

        const double rel = error / (fabs(A_orig[i]) + 1e-10);
        relError = std::max(relError, rel);
    }

    printf("Max absolute error: %.10e\n", maxError);
    printf("Max relative error: %.10e\n", relError);

    // Check if error is within tolerance
    if (relError > 1e-6) {
        printf("Validation failed: relative error too large\n");
        return false;
    }

    return true;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Matrix size (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

static bool factorizeDiagBlock(double* A, int nb, size_t globalBase) {
    for (int j = 0; j < nb; ++j) {
        double sum = 0.0;
        for (int k = 0; k < j; ++k) {
            const double v = A[j * nb + k];
            sum += v * v;
        }
        const double val = A[j * nb + j] - sum;
        if (val <= 0.0) {
            printf("Error: Matrix is not positive definite at diagonal element %zu\n",
                   globalBase + (size_t)j);
            return false;
        }
        const double diag = sqrt(val);
        A[j * nb + j] = diag;
        for (int i = j + 1; i < nb; ++i) {
            double s = 0.0;
            const double* rowI = A + (size_t)i * nb;
            const double* rowJ = A + (size_t)j * nb;
            for (int k = 0; k < j; ++k) {
                s += rowI[k] * rowJ[k];
            }
            A[(size_t)i * nb + j] = (rowI[j] - s) / diag;
        }
        for (int i = 0; i < j; ++i) {
            A[(size_t)i * nb + j] = 0.0;
        }
    }
    return true;
}

bool choleskyDecompositionDistributed(std::vector<double>& local, int lbr, int n,
                                      int nb, int rank, int size, int NB,
                                      double* d_local, double* d_panel,
                                      double* d_lkk,
                                      int* d_li, int* d_gi, int* d_gj,
                                      std::vector<double>& sendbuf,
                                      std::vector<double>& recvbuf,
                                      std::vector<double>& panelHost,
                                      std::vector<double>& lkk,
                                      std::vector<int>& h_li,
                                      std::vector<int>& h_gi,
                                      std::vector<int>& h_gj) {
    const size_t blk = (size_t)nb * nb;
    const size_t blkBytes = blk * sizeof(double);
    const size_t rowBytes = (size_t)nb * sizeof(double);

    for (int k = 0; k < NB; ++k) {
        const int diagOwner = k % size;

        // Collect this rank's owned block rows in [k, NB)
        std::vector<int> owned;
        owned.reserve(lbr);
        for (int i = k; i < NB; ++i) {
            if (i % size == rank) owned.push_back(i);
        }

        // Factor diagonal block on its owner
        if (rank == diagOwner) {
            const int li = (k - rank) / size;
            CUDA_CHECK(cudaMemcpy2D(lkk.data(), rowBytes,
                                    d_local + (size_t)li * nb * n + (size_t)k * nb,
                                    (size_t)n * sizeof(double), rowBytes, nb,
                                    cudaMemcpyDeviceToHost));
            if (!factorizeDiagBlock(lkk.data(), nb, (size_t)k * nb)) {
                int fail = 1;
                MPI_Bcast(&fail, 1, MPI_INT, diagOwner, MPI_COMM_WORLD);
                return false;
            }
        }
        int fail = 0;
        MPI_Bcast(&fail, 1, MPI_INT, diagOwner, MPI_COMM_WORLD);
        if (fail) return false;
        MPI_Bcast(lkk.data(), (int)blk, MPI_DOUBLE, diagOwner, MPI_COMM_WORLD);

        // Update diagonal block in device memory and run panel TRSM on GPU
        if (rank == diagOwner) {
            const int li = (k - rank) / size;
            CUDA_CHECK(cudaMemcpy2D(d_local + (size_t)li * nb * n + (size_t)k * nb,
                                    (size_t)n * sizeof(double), lkk.data(), rowBytes,
                                    rowBytes, nb, cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMemcpy(d_lkk, lkk.data(), blkBytes,
                              cudaMemcpyHostToDevice));

        std::vector<int> trsmLis;
        trsmLis.reserve(owned.size());
        for (size_t s = 0; s < owned.size(); ++s) {
            const int i = owned[s];
            if (i > k) {
                trsmLis.push_back((i - rank) / size);
            }
        }
        const int nBelow = (int)trsmLis.size();
        if (nBelow > 0) {
            CUDA_CHECK(cudaMemcpy(d_li, trsmLis.data(), (size_t)nBelow * sizeof(int),
                                  cudaMemcpyHostToDevice));
            const int totalTasks = nBelow * nb;
            const int grid = (totalTasks + 7) / 8;
            if (nb == 64) {
                trsmPanelKernel<64><<<grid, 256>>>(d_local, d_lkk, n, k, nb,
                                                   nBelow, d_li);
            } else {
                trsmPanelKernel<128><<<grid, 256>>>(d_local, d_lkk, n, k, nb,
                                                    nBelow, d_li);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        // Collect panel blocks into the send buffer
        for (size_t s = 0; s < owned.size(); ++s) {
            const int i = owned[s];
            const int li = (i - rank) / size;
            double* dst = sendbuf.data() + s * blk;
            if (i == k) {
                std::memcpy(dst, lkk.data(), blkBytes);
            } else {
                CUDA_CHECK(cudaMemcpy2D(dst, rowBytes,
                                        d_local + (size_t)li * nb * n + (size_t)k * nb,
                                        (size_t)n * sizeof(double), rowBytes, nb,
                                        cudaMemcpyDeviceToHost));
            }
        }

        // All-gatherv the complete panel column
        std::vector<int> counts(size, 0);
        std::vector<int> displs(size, 0);
        for (int i = k; i < NB; ++i) counts[i % size]++;
        int totalBlocks = 0;
        for (int r = 0; r < size; ++r) {
            counts[r] *= (int)blk;
            displs[r] = totalBlocks;
            totalBlocks += counts[r];
        }
        const int sendCount = (int)owned.size() * (int)blk;
        MPI_Allgatherv(sendbuf.data(), sendCount, MPI_DOUBLE,
                       recvbuf.data(), counts.data(), displs.data(), MPI_DOUBLE,
                       MPI_COMM_WORLD);

        // Reorder gathered panel blocks to global block-row order
        std::vector<int> pos(size);
        for (int r = 0; r < size; ++r) pos[r] = displs[r];
        for (int i = k; i < NB; ++i) {
            const int r = i % size;
            std::memcpy(panelHost.data() + (size_t)(i - k) * blk,
                        recvbuf.data() + pos[r], blkBytes);
            pos[r] += (int)blk;
        }

        const int panelBlocks = NB - k;
        CUDA_CHECK(cudaMemcpy(d_panel, panelHost.data(),
                              (size_t)panelBlocks * blkBytes,
                              cudaMemcpyHostToDevice));

        // Build trailing-update work list for this rank's owned block rows
        int cnt = 0;
        for (int li = 0; li < lbr; ++li) {
            const int bi = rank + li * size;
            if (bi <= k) continue;
            for (int bj = k + 1; bj <= bi; ++bj) {
                h_li[cnt] = li;
                h_gi[cnt] = bi;
                h_gj[cnt] = bj;
                ++cnt;
            }
        }

        if (cnt > 0) {
            CUDA_CHECK(cudaMemcpy(d_li, h_li.data(), (size_t)cnt * sizeof(int),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_gi, h_gi.data(), (size_t)cnt * sizeof(int),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_gj, h_gj.data(), (size_t)cnt * sizeof(int),
                                  cudaMemcpyHostToDevice));
            if (nb == 64) {
                trailingUpdateKernel<64, 16, 16><<<cnt, dim3(16, 16)>>>(
                    d_local, d_panel, n, k, cnt, d_li, d_gi, d_gj);
            } else {
                trailingUpdateKernel<128, 32, 16><<<cnt, dim3(32, 16)>>>(
                    d_local, d_panel, n, k, cnt, d_li, d_gi, d_gj);
            }
            CUDA_CHECK(cudaGetLastError());
        }
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    if ((size_t)lbr * nb * n > 0) {
        CUDA_CHECK(cudaMemcpy(local.data(), d_local,
                              (size_t)lbr * nb * n * sizeof(double),
                              cudaMemcpyDeviceToHost));
    }
    return true;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    size_t n = 512;
    bool validate = false;
    bool printResults = false;
    bool parseOk = true;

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
            parseOk = false;
        }
    }
    if (!parseOk) {
        MPI_Finalize();
        return 1;
    }

    const int nb = (n >= 1024) ? 128 : 64;
    const int NB = (int)((n + nb - 1) / nb);
    const int N = NB * nb;
    const int lbr = (rank < NB) ? (NB - rank + size - 1) / size : 0;

    // Assign one GPU per local rank
    MPI_Comm localComm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                        &localComm);
    int localRank = 0, localSize = 1;
    MPI_Comm_rank(localComm, &localRank);
    MPI_Comm_size(localComm, &localSize);
    int devCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&devCount));
    if (devCount > 0) {
        CUDA_CHECK(cudaSetDevice(localRank % devCount));
    }
    MPI_Comm_free(&localComm);

    if (rank == 0) {
        printf("Cholesky Decomposition Benchmark\n");
        printf("Matrix size: %zu x %zu\n", n, n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    std::vector<double> A_input;
    std::vector<double> A_orig;
    if (rank == 0) {
        A_input.resize(n * n);
        if (rank == 0) printf("Generating positive definite matrix...\n");
        generatePositiveDefiniteMatrix(A_input, n);
        if (validate) A_orig = A_input;
    }

    // Build padded matrix on rank 0 and distribute cyclic block rows
    std::vector<double> padded;
    std::vector<int> scounts(size, 0), sdispls(size, 0);
    if (rank == 0) {
        padded.assign((size_t)N * N, 0.0);
        for (size_t i = 0; i < n; ++i) {
            std::memcpy(padded.data() + i * N, A_input.data() + i * n,
                        n * sizeof(double));
        }
        for (int i = (int)n; i < N; ++i) padded[(size_t)i * N + i] = 1.0;

        std::vector<double> packed((size_t)N * N);
        int offset = 0;
        for (int r = 0; r < size; ++r) {
            sdispls[r] = offset;
            const int rlbr = (r < NB) ? (NB - r + size - 1) / size : 0;
            int rcount = 0;
            for (int t = 0; t < rlbr; ++t) {
                const int bi = r + t * size;
                std::memcpy(packed.data() + offset + (size_t)t * nb * N,
                            padded.data() + (size_t)bi * nb * N,
                            (size_t)nb * N * sizeof(double));
                rcount += nb * N;
            }
            scounts[r] = rcount;
            offset += rcount;
        }
        // Reuse A_input storage for scatter packing? padded still needed? No.
        // We send directly from packed via a temporary swap below.
        std::swap(padded, packed);
        // Now padded holds the packed layout, and packed holds the full matrix.
        // Keep full matrix in packed? not needed; free it.
        std::vector<double>().swap(packed);
    }

    std::vector<double> local((size_t)lbr * nb * N, 0.0);
    MPI_Scatterv(padded.data(), scounts.data(), sdispls.data(), MPI_DOUBLE,
                 local.data(), lbr * nb * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    std::vector<double>().swap(padded);

    double* d_local = nullptr;
    double* d_panel = nullptr;
    double* d_lkk = nullptr;
    int* d_li = nullptr;
    int* d_gi = nullptr;
    int* d_gj = nullptr;
    const size_t localElems = std::max<size_t>(1, (size_t)lbr * nb * N);
    const size_t panelElems = std::max<size_t>(1, (size_t)NB * nb * nb);
    const int maxUpdates = std::max(1, lbr * NB + lbr + 1);
    CUDA_CHECK(cudaMalloc(&d_local, localElems * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_panel, panelElems * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_lkk, (size_t)nb * nb * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_li, (size_t)maxUpdates * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_gi, (size_t)maxUpdates * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_gj, (size_t)maxUpdates * sizeof(int)));
    if ((size_t)lbr * nb * N > 0) {
        CUDA_CHECK(cudaMemcpy(d_local, local.data(),
                              (size_t)lbr * nb * N * sizeof(double),
                              cudaMemcpyHostToDevice));
    }

    std::vector<double> sendbuf(std::max<size_t>(1, (size_t)lbr * nb * nb), 0.0);
    std::vector<double> recvbuf(panelElems, 0.0);
    std::vector<double> panelHost(panelElems, 0.0);
    std::vector<double> lkk((size_t)nb * nb, 0.0);
    std::vector<int> h_li(maxUpdates, 0), h_gi(maxUpdates, 0), h_gj(maxUpdates, 0);

    if (rank == 0) printf("Computing Cholesky decomposition...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    bool success = choleskyDecompositionDistributed(
        local, lbr, N, nb, rank, size, NB, d_local, d_panel, d_lkk, d_li, d_gi, d_gj,
        sendbuf, recvbuf, panelHost, lkk, h_li, h_gi, h_gj);

    MPI_Barrier(MPI_COMM_WORLD);
    double end = MPI_Wtime();
    double elapsed = end - start;

    // Gather distributed result to rank 0
    std::vector<int> gcounts(size, 0), gdispls(size, 0);
    {
        int offset = 0;
        for (int r = 0; r < size; ++r) {
            const int rlbr = (r < NB) ? (NB - r + size - 1) / size : 0;
            const int cnt = rlbr * nb * N;
            gcounts[r] = cnt;
            gdispls[r] = offset;
            offset += cnt;
        }
    }
    std::vector<double> gathered;
    if (rank == 0) gathered.resize((size_t)N * N);
    MPI_Gatherv(local.data(), lbr * nb * N, MPI_DOUBLE,
                rank == 0 ? gathered.data() : nullptr, gcounts.data(),
                gdispls.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    CUDA_CHECK(cudaFree(d_local));
    CUDA_CHECK(cudaFree(d_panel));
    CUDA_CHECK(cudaFree(d_lkk));
    CUDA_CHECK(cudaFree(d_li));
    CUDA_CHECK(cudaFree(d_gi));
    CUDA_CHECK(cudaFree(d_gj));

    if (!success) {
        if (rank == 0) printf("Cholesky decomposition failed\n");
        MPI_Finalize();
        return 1;
    }

    if (rank == 0) {
        std::vector<double> paddedFull((size_t)N * N, 0.0);
        for (int r = 0; r < size; ++r) {
            const int rlbr = (r < NB) ? (NB - r + size - 1) / size : 0;
            for (int t = 0; t < rlbr; ++t) {
                const int bi = r + t * size;
                std::memcpy(paddedFull.data() + (size_t)bi * nb * N,
                            gathered.data() + gdispls[r] + (size_t)t * nb * N,
                            (size_t)nb * N * sizeof(double));
            }
        }
        std::vector<double> L((size_t)n * n, 0.0);
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j <= i; ++j) {
                L[i * n + j] = paddedFull[i * N + j];
            }
        }

        long long durationMs = (long long)(elapsed * 1000.0);
        printf("Computation time: %lld ms\n", durationMs);

        double ops = (double)n * n * n / 3.0;
        double gflops = (elapsed > 0.0) ? (ops / elapsed / 1e9) : 0.0;
        printf("Performance: %.3f GFLOPS\n", gflops);

        if (printResults) {
            print_results(L, "CholeskyL");
        }
        if (validate) {
            printf("Validating result...\n");
            bool valid = validateCholesky(L, A_orig, n);
            if (valid) {
                printf("Validation: PASSED\n");
                MPI_Finalize();
                return 0;
            } else {
                printf("Validation: FAILED\n");
                MPI_Finalize();
                return 1;
            }
        }
    }

    MPI_Finalize();
    return 0;
}
