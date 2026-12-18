#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cctype>
#include <unistd.h>

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "../common/results_output.hpp"

struct BlockInfo {
    int br;
    size_t row0;
    size_t size;
    size_t localOff;
};

struct Dist {
    size_t n = 0;
    size_t NB = 0;
    size_t nb = 0;
    int rank = 0;
    int P = 1;
    std::vector<int> owner;
    std::vector<BlockInfo> localBlocks;
    size_t localRows = 0;
    std::vector<size_t> rowGlobal;
    std::vector<long long> localRowsByRank;
};

static int detectThreadsPerCore() {
    FILE* f = fopen("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list", "r");
    if (!f) return 1;
    char buf[256];
    if (!fgets(buf, sizeof(buf), f)) {
        fclose(f);
        return 1;
    }
    fclose(f);
    int count = 0;
    const char* p = buf;
    while (*p && *p != '\n') {
        if (std::isdigit((unsigned char)*p)) {
            char* end = nullptr;
            long a = strtol(p, &end, 10);
            p = end;
            if (*p == '-') {
                long b = strtol(p + 1, &end, 10);
                p = end;
                count += (int)(b - a + 1);
            } else {
                count += 1;
            }
        } else {
            ++p;
        }
    }
    return std::max(1, count);
}

static void cudaCheck(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error (%s): %s\n", msg, cudaGetErrorString(err));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

static void cublasCheck(cublasStatus_t st, const char* msg) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS error (%s): status %d\n", msg, (int)st);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

static size_t chooseBlockSize(size_t n) {
    if (n <= 128) return 32;
    if (n == 512) return 128;
    if (n <= 1024) return 64;
    return 128;
}

static Dist buildDistribution(size_t n, size_t NB, int rank, int P) {
    Dist d;
    d.n = n;
    d.NB = NB;
    d.nb = (n == 0) ? 0 : (n + NB - 1) / NB;
    d.rank = rank;
    d.P = P;
    d.owner.assign(d.nb, 0);

    std::vector<double> load(P, 0.0);
    for (long long br = (long long)d.nb - 1; br >= 0; --br) {
        double w = 0.5 * (double)br * (double)br + 1.5 * (double)br + 1.0;
        int best = 0;
        for (int r = 1; r < P; ++r) {
            if (load[r] < load[best] - 1e-12) best = r;
        }
        d.owner[(size_t)br] = best;
        load[best] += w;
    }

    d.localRowsByRank.assign(P, 0);
    for (size_t br = 0; br < d.nb; ++br) {
        size_t row0 = br * NB;
        size_t sz = std::min(NB, n - row0);
        d.localRowsByRank[d.owner[br]] += (long long)sz;
    }

    d.localRows = 0;
    for (size_t br = 0; br < d.nb; ++br) {
        if (d.owner[br] != rank) continue;
        size_t row0 = br * NB;
        size_t sz = std::min(NB, n - row0);
        BlockInfo b;
        b.br = (int)br;
        b.row0 = row0;
        b.size = sz;
        b.localOff = d.localRows;
        d.localBlocks.push_back(b);
        d.localRows += sz;
    }

    d.rowGlobal.resize(d.localRows);
    for (const auto& b : d.localBlocks) {
        for (size_t r = 0; r < b.size; ++r) {
            d.rowGlobal[b.localOff + r] = b.row0 + r;
        }
    }
    return d;
}

static void generatePositiveDefiniteMatrix(const Dist& d,
                                           std::vector<double>& A_local,
                                           double* A_dev,
                                           cublasHandle_t handle) {
    const size_t n = d.n;
    if (n == 0 || d.localRows == 0) {
        A_local.assign(d.localRows * n, 0.0);
        return;
    }

    std::vector<double> B(n * n);
    unsigned int seed = 42;
    for (size_t i = 0; i < n * n; ++i) {
        B[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
    }

    bool bPinned = false;
    if (cudaHostRegister(B.data(), n * n * sizeof(double), cudaHostRegisterDefault) == cudaSuccess) {
        bPinned = true;
    } else {
        cudaGetLastError();
    }
    double* B_dev = nullptr;
    double* Bsub_dev = nullptr;
    cudaCheck(cudaMalloc(&B_dev, n * n * sizeof(double)), "malloc B");
    cudaCheck(cudaMalloc(&Bsub_dev, d.localRows * n * sizeof(double)), "malloc Bsub");
    cudaCheck(cudaMemcpy(B_dev, B.data(), n * n * sizeof(double), cudaMemcpyHostToDevice),
              "copy B");
    for (const auto& b : d.localBlocks) {
        cudaCheck(cudaMemcpy(Bsub_dev + b.localOff * n, B.data() + b.row0 * n,
                              b.size * n * sizeof(double), cudaMemcpyHostToDevice),
                  "copy Bsub");
    }
    if (bPinned) cudaCheck(cudaHostUnregister(B.data()), "unregister B");
    std::vector<double>().swap(B);

    double alpha = 1.0;
    double beta = 0.0;
    cublasCheck(cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                            (int)n, (int)d.localRows, (int)n,
                            &alpha, B_dev, (int)n,
                            Bsub_dev, (int)n,
                            &beta, A_dev, (int)n),
                "generation dgemm");
    cudaCheck(cudaDeviceSynchronize(), "sync generation");
    cudaCheck(cudaFree(B_dev), "free B");
    cudaCheck(cudaFree(Bsub_dev), "free Bsub");

    A_local.resize(d.localRows * n);
    cudaCheck(cudaMemcpy(A_local.data(), A_dev, d.localRows * n * sizeof(double),
                          cudaMemcpyDeviceToHost),
              "copy A");

    #pragma omp parallel for schedule(static)
    for (long long li = 0; li < (long long)d.localRows; ++li) {
        const size_t gi = d.rowGlobal[(size_t)li];
        A_local[(size_t)li * n + gi] += (double)n;
    }

    cudaCheck(cudaMemcpy(A_dev, A_local.data(), d.localRows * n * sizeof(double),
                          cudaMemcpyHostToDevice),
              "upload A");
}

static bool choleskyDecomposition(const Dist& d,
                                  double* A_dev,
                                  std::vector<double>& A_local,
                                  cublasHandle_t handle,
                                  MPI_Comm nodeComm,
                                  int nodeSize) {
    const size_t n = d.n;
    const size_t NB = d.NB;
    const size_t nb = d.nb;
    const int rank = d.rank;
    const int P = d.P;
    if (n == 0 || nb == 0) return true;

    std::vector<size_t> blockStart(nb), blockSize(nb);
    std::vector<size_t> localOffByBr(nb, 0);
    for (size_t br = 0; br < nb; ++br) {
        blockStart[br] = br * NB;
        blockSize[br] = std::min(NB, n - blockStart[br]);
    }
    for (const auto& b : d.localBlocks) {
        localOffByBr[(size_t)b.br] = b.localOff;
    }

    size_t maxLocalRows = 0;
    for (int r = 0; r < P; ++r) {
        maxLocalRows = std::max(maxLocalRows, (size_t)d.localRowsByRank[r]);
    }
    std::vector<double> L11(NB * NB);
    std::vector<double> sendBuf(maxLocalRows * NB);
    std::vector<double> recvBuf((size_t)P * maxLocalRows * NB);
    std::vector<double> W(n * NB);
    std::vector<int> counts(P);
    std::vector<size_t> srcOff(P);
    std::vector<size_t> blockOff(nb);

    const bool useShared = (nodeSize == P);
    MPI_Win win = MPI_WIN_NULL;
    double* winBase = nullptr;
    size_t segStride = 0;
    std::vector<double*> sharedByWorld;
    if (useShared) {
        segStride = maxLocalRows * NB;
        MPI_Aint winBytes = (MPI_Aint)(2 * segStride * sizeof(double));
        int rc = MPI_Win_allocate_shared(winBytes, 1, MPI_INFO_NULL, nodeComm, &winBase, &win);
        if (rc != MPI_SUCCESS) {
            fprintf(stderr, "MPI shared window allocation failed\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        std::vector<int> worldRanks(P);
        MPI_Allgather(&rank, 1, MPI_INT, worldRanks.data(), 1, MPI_INT, nodeComm);
        sharedByWorld.assign(P, nullptr);
        for (int nr = 0; nr < nodeSize; ++nr) {
            double* p = nullptr;
            MPI_Aint sz = 0;
            int disp = 0;
            MPI_Win_shared_query(win, nr, &sz, &disp, &p);
            sharedByWorld[worldRanks[nr]] = p;
        }
        MPI_Win_lock_all(MPI_MODE_NOCHECK, win);
    }

    double* W_dev = nullptr;
    bool wPinned = false;
    if (n * NB > 0) {
        if (cudaHostRegister(W.data(), n * NB * sizeof(double),
                             cudaHostRegisterDefault) == cudaSuccess) {
            wPinned = true;
        } else {
            cudaGetLastError();
        }
    }
    if (d.localRows > 0) {
        cudaCheck(cudaMalloc(&W_dev, n * NB * sizeof(double)), "malloc W");
    }

    const double minusOne = -1.0;
    const double one = 1.0;
    bool ok = true;

    for (size_t k = 0; k < nb; ++k) {
        const size_t kk = blockSize[k];
        const int own = d.owner[k];

        int err = 0;
        unsigned long long errIdx = 0;

        if (own == rank) {
            const size_t off = localOffByBr[k];
            double* diag = L11.data();
            if (d.localRows > 0) {
                cudaCheck(cudaMemcpy2D(diag, kk * sizeof(double),
                                       A_dev + off * n + k * NB, n * sizeof(double),
                                       kk * sizeof(double), kk,
                                       cudaMemcpyDeviceToHost),
                          "copy diagonal");
            }

            for (size_t i = 0; i < kk && !err; ++i) {
                for (size_t j = 0; j <= i; ++j) {
                    double sum = 0.0;
                    const double* ri = diag + i * kk;
                    const double* rj = diag + j * kk;
                    #pragma omp simd reduction(+:sum)
                    for (size_t t = 0; t < j; ++t) {
                        sum += ri[t] * rj[t];
                    }
                    if (i == j) {
                        const double val = diag[i * kk + i] - sum;
                        if (val <= 0.0) {
                            err = 1;
                            errIdx = (unsigned long long)(k * NB + j);
                            break;
                        }
                        diag[i * kk + i] = sqrt(val);
                    } else {
                        diag[i * kk + j] = (diag[i * kk + j] - sum) / diag[j * kk + j];
                    }
                }
                if (!err) {
                    for (size_t j = i + 1; j < kk; ++j) diag[i * kk + j] = 0.0;
                }
            }

            if (!err) {
                for (size_t i = 0; i < kk; ++i) {
                    memcpy(A_local.data() + (off + i) * n + k * NB,
                           &diag[i * kk], kk * sizeof(double));
                }
            }
        }

        MPI_Bcast(&err, 1, MPI_INT, own, MPI_COMM_WORLD);
        if (err) {
            MPI_Bcast(&errIdx, 1, MPI_UNSIGNED_LONG_LONG, own, MPI_COMM_WORLD);
            if (rank == 0) {
                printf("Error: Matrix is not positive definite at diagonal element %llu\n",
                       errIdx);
            }
            ok = false;
            break;
        }

        MPI_Bcast(L11.data(), (int)(kk * kk), MPI_DOUBLE, own, MPI_COMM_WORLD);

        if (k + 1 >= nb) continue;

        const size_t firstLb = (size_t)(std::upper_bound(
            d.localBlocks.begin(), d.localBlocks.end(), (int)k,
            [](int val, const BlockInfo& b) { return val < b.br; }) - d.localBlocks.begin());
        const size_t rowStart = (firstLb < d.localBlocks.size())
                                    ? d.localBlocks[firstLb].localOff
                                    : d.localRows;
        const size_t nLocalTrailRows = d.localRows - rowStart;

        const size_t panelBase = rowStart * n + k * NB;
        if (nLocalTrailRows > 0) {
            if (d.localRows > 0) {
                cudaCheck(cudaMemcpy2D(A_local.data() + panelBase, n * sizeof(double),
                                       A_dev + panelBase, n * sizeof(double),
                                       kk * sizeof(double), nLocalTrailRows,
                                       cudaMemcpyDeviceToHost),
                          "copy panel d2h");
            }

            #pragma omp parallel for schedule(static)
            for (long long r = 0; r < (long long)nLocalTrailRows; ++r) {
                double* row = A_local.data() + (rowStart + (size_t)r) * n + k * NB;
                for (size_t j = 0; j < kk; ++j) {
                    double s = row[j];
                    const double* lrow = &L11[j * kk];
                    #pragma omp simd reduction(-:s)
                    for (size_t t = 0; t < j; ++t) s -= row[t] * lrow[t];
                    row[j] = s / lrow[j];
                }
            }

            if (d.localRows > 0) {
                cudaCheck(cudaMemcpy2D(A_dev + panelBase, n * sizeof(double),
                                       A_local.data() + panelBase, n * sizeof(double),
                                       kk * sizeof(double), nLocalTrailRows,
                                       cudaMemcpyHostToDevice),
                          "copy panel h2d");
            }

            #pragma omp parallel for schedule(static)
            for (long long r = 0; r < (long long)nLocalTrailRows; ++r) {
                memcpy(sendBuf.data() + (size_t)r * kk,
                       A_local.data() + (rowStart + (size_t)r) * n + k * NB,
                       kk * sizeof(double));
            }
        }

        std::fill(counts.begin(), counts.end(), 0);
        for (size_t br = k + 1; br < nb; ++br) {
            counts[d.owner[br]] += (int)(blockSize[br] * kk);
        }
        const size_t colStart = (k + 1) * NB;
        size_t wRowsNeeded = 0;
        const size_t maxBr = (nLocalTrailRows > 0)
                                 ? (size_t)d.localBlocks.back().br
                                 : k;
        int maxCount = 0;
        const int localPadCount = (int)(nLocalTrailRows * kk);

        size_t bufIdx = 0;
        if (useShared) {
            bufIdx = k & 1;
            double* mySeg = winBase + bufIdx * segStride;
            if (localPadCount > 0) {
                memcpy(mySeg, sendBuf.data(), (size_t)localPadCount * sizeof(double));
            }
            MPI_Win_sync(win);
            MPI_Barrier(nodeComm);
        } else {
            for (int r = 0; r < P; ++r) maxCount = std::max(maxCount, counts[r]);
            MPI_Allgather(sendBuf.data(), maxCount, MPI_DOUBLE,
                          recvBuf.data(), maxCount, MPI_DOUBLE, MPI_COMM_WORLD);
        }

        if (nLocalTrailRows > 0) {
            const size_t neededEnd = std::min(n, (maxBr + 1) * NB);
            wRowsNeeded = neededEnd - colStart;

            std::fill(srcOff.begin(), srcOff.end(), (size_t)0);
            for (size_t br = k + 1; br <= maxBr; ++br) {
                const int r = d.owner[br];
                blockOff[br] = srcOff[r];
                srcOff[r] += blockSize[br] * kk;
            }

            #pragma omp parallel for schedule(static)
            for (long long bri = (long long)k + 1; bri <= (long long)maxBr; ++bri) {
                const size_t br = (size_t)bri;
                const int r = d.owner[br];
                const size_t sz = blockSize[br];
                const double* src;
                if (useShared) {
                    src = sharedByWorld[r] + bufIdx * segStride + blockOff[br];
                } else {
                    src = recvBuf.data() + (size_t)r * maxCount + blockOff[br];
                }
                double* dst = W.data() + (br - (k + 1)) * NB * kk;
                memcpy(dst, src, sz * kk * sizeof(double));
            }
        }

        if (nLocalTrailRows > 0) {
            cudaCheck(cudaMemcpy(W_dev, W.data(), wRowsNeeded * kk * sizeof(double),
                                 cudaMemcpyHostToDevice),
                      "copy W");
            for (size_t li = firstLb; li < d.localBlocks.size(); ++li) {
                const auto& b = d.localBlocks[li];
                const int br = b.br;
                const size_t blockEnd = blockStart[br] + blockSize[br];
                const size_t ncols = blockEnd - colStart;
                const double* Aop = W_dev;
                const double* Bop = A_dev + b.localOff * n + k * NB;
                double* Cop = A_dev + b.localOff * n + colStart;
                cublasCheck(cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                        (int)ncols, (int)b.size, (int)kk,
                                        &minusOne, Aop, (int)kk,
                                        Bop, (int)n,
                                        &one, Cop, (int)n),
                            "trailing update dgemm");
            }
            cudaCheck(cudaDeviceSynchronize(), "sync trailing update");
        }
    }

    if (W_dev) cudaCheck(cudaFree(W_dev), "free W");
    if (wPinned) cudaCheck(cudaHostUnregister(W.data()), "unregister W");
    if (useShared) {
        MPI_Barrier(nodeComm);
        MPI_Win_unlock_all(win);
        MPI_Win_free(&win);
    }
    return ok;
}

static std::vector<double> gatherMatrixToRoot(const std::vector<double>& localA,
                                              size_t localRows,
                                              const Dist& d,
                                              bool zeroUpper) {
    const size_t n = d.n;
    const int rank = d.rank;
    const int P = d.P;
    std::vector<int> counts(P, 0), displs(P, 0);
    long long prefix = 0;
    for (int r = 0; r < P; ++r) {
        long long c = d.localRowsByRank[r] * (long long)n;
        counts[r] = (int)c;
        displs[r] = (int)prefix;
        prefix += c;
    }
    const int localCount = (int)(localRows * n);
    std::vector<double> recv;
    if (rank == 0 && n * n > 0) recv.resize(n * n);
    MPI_Gatherv(localA.empty() ? nullptr : localA.data(), localCount, MPI_DOUBLE,
                (rank == 0 && n * n > 0) ? recv.data() : nullptr,
                counts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank != 0) return std::vector<double>();

    std::vector<double> full(n * n, 0.0);
    const size_t NB = d.NB;
    const size_t nb = d.nb;
    std::vector<size_t> srcBlockOff(P, 0);
    for (size_t br = 0; br < nb; ++br) {
        const int r = d.owner[br];
        const size_t row0 = br * NB;
        const size_t sz = std::min(NB, n - row0);
        const double* src = recv.data() + displs[r] + srcBlockOff[r];
        double* dst = full.data() + row0 * n;
        memcpy(dst, src, sz * n * sizeof(double));
        srcBlockOff[r] += sz * n;
    }
    if (zeroUpper) {
        #pragma omp parallel for schedule(static)
        for (long long i = 0; i < (long long)n; ++i) {
            double* row = full.data() + (size_t)i * n;
            for (size_t j = (size_t)i + 1; j < n; ++j) row[j] = 0.0;
        }
    }
    return full;
}

static bool validateCholesky(const std::vector<double>& L,
                             const std::vector<double>& A_orig,
                             const size_t n,
                             cublasHandle_t handle) {
    double maxError = 0.0;
    double relError = 0.0;

    if (n > 0) {
        double* L_dev = nullptr;
        double* C_dev = nullptr;
        cudaCheck(cudaMalloc(&L_dev, n * n * sizeof(double)), "malloc validation L");
        cudaCheck(cudaMalloc(&C_dev, n * n * sizeof(double)), "malloc validation C");
        cudaCheck(cudaMemcpy(L_dev, L.data(), n * n * sizeof(double), cudaMemcpyHostToDevice),
                  "copy validation L");
        double alpha = 1.0;
        double beta = 0.0;
        cublasCheck(cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                (int)n, (int)n, (int)n,
                                &alpha, L_dev, (int)n, L_dev, (int)n,
                                &beta, C_dev, (int)n),
                    "validation dgemm");
        cudaCheck(cudaDeviceSynchronize(), "sync validation");
        std::vector<double> Cbuf(n * n);
        cudaCheck(cudaMemcpy(Cbuf.data(), C_dev, n * n * sizeof(double),
                             cudaMemcpyDeviceToHost),
                  "copy validation C");
        cudaCheck(cudaFree(L_dev), "free validation L");
        cudaCheck(cudaFree(C_dev), "free validation C");

        #pragma omp parallel for schedule(static) reduction(max:maxError, relError)
        for (long long i = 0; i < (long long)n; ++i) {
            const size_t ii = (size_t)i;
            for (size_t j = 0; j < n; ++j) {
                const double rec = Cbuf[ii * n + j];
                const double orig = A_orig[ii * n + j];
                const double error = fabs(rec - orig);
                if (error > maxError) maxError = error;
                const double rel = error / (fabs(orig) + 1e-10);
                if (rel > relError) relError = rel;
            }
        }
    }

    printf("Max absolute error: %.10e\n", maxError);
    printf("Max relative error: %.10e\n", relError);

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

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    size_t n = 512;
    bool validate = false;
    bool printResults = false;
    bool showHelp = false;
    bool badOption = false;
    const char* badArg = nullptr;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n = (size_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            showHelp = true;
        } else {
            badOption = true;
            badArg = argv[i];
            break;
        }
    }

    if (showHelp) {
        if (rank == 0) printUsage(argv[0]);
        MPI_Finalize();
        return 0;
    }
    if (badOption) {
        if (rank == 0) {
            printf("Unknown option: %s\n", badArg);
            printUsage(argv[0]);
        }
        MPI_Finalize();
        return 1;
    }

    MPI_Comm nodeComm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &nodeComm);
    int localRank = 0, localSize = 1;
    MPI_Comm_rank(nodeComm, &localRank);
    MPI_Comm_size(nodeComm, &localSize);

    const int initMaxThreads = omp_get_max_threads();
    const bool ompEnvSet = (getenv("OMP_NUM_THREADS") != nullptr);
    int physicalThreads = initMaxThreads;
    const int siblings = detectThreadsPerCore();
    if (siblings > 1 && initMaxThreads % siblings == 0) {
        physicalThreads = initMaxThreads / siblings;
    }
    if (!ompEnvSet) {
        long nodeLogical = sysconf(_SC_NPROCESSORS_ONLN);
        int nodePhysical = physicalThreads;
        if (nodeLogical > 0) {
            nodePhysical = (siblings > 1) ? (int)(nodeLogical / siblings)
                                          : (int)nodeLogical;
        }
        int perRank = nodePhysical / localSize;
        int maskPhysical = physicalThreads;
        int t = std::min(std::max(1, perRank), std::max(1, maskPhysical));
        omp_set_num_threads(t);
    }

    int gpuCount = 0;
    cudaCheck(cudaGetDeviceCount(&gpuCount), "get device count");
    if (gpuCount <= 0) {
        if (rank == 0) fprintf(stderr, "CUDA error: no GPU device available\n");
        MPI_Comm_free(&nodeComm);
        MPI_Finalize();
        return 1;
    }
    const int device = localRank % gpuCount;
    cudaCheck(cudaSetDevice(device), "set device");
    cublasHandle_t handle = nullptr;
    cublasCheck(cublasCreate(&handle), "cublasCreate");

    const size_t NB = chooseBlockSize(n);
    Dist dist = buildDistribution(n, NB, rank, size);

    if (rank == 0) {
        printf("Cholesky Decomposition Benchmark\n");
        printf("Matrix size: %zu x %zu\n", n, n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Generating positive definite matrix...\n");
    }

    double* A_dev = nullptr;
    if (dist.localRows > 0 && n > 0) {
        cudaCheck(cudaMalloc(&A_dev, dist.localRows * n * sizeof(double)), "malloc A");
    }

    std::vector<double> A_local;
    generatePositiveDefiniteMatrix(dist, A_local, A_dev, handle);

    bool aPinned = false;
    if (!A_local.empty()) {
        if (cudaHostRegister(A_local.data(), A_local.size() * sizeof(double),
                             cudaHostRegisterDefault) == cudaSuccess) {
            aPinned = true;
        } else {
            cudaGetLastError();
        }
    }

    std::vector<double> A_orig_local;
    if (validate) A_orig_local = A_local;

    if (rank == 0) {
        printf("Computing Cholesky decomposition...\n");
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    bool success = choleskyDecomposition(dist, A_dev, A_local, handle, nodeComm, localSize);

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    int ret = 0;
    if (!success) {
        if (rank == 0) printf("Cholesky decomposition failed\n");
        ret = 1;
    } else {
        if (rank == 0) {
            printf("Computation time: %ld ms\n", (long)duration.count());
            double ops = (double)n * n * n / 3.0;
            double gflops = ops / (duration.count() / 1000.0) / 1e9;
            printf("Performance: %.3f GFLOPS\n", gflops);
        }

        const bool needFull = printResults || validate;
        std::vector<double> Lfull;
        if (needFull) {
            Lfull = gatherMatrixToRoot(A_local, dist.localRows, dist, true);
            if (rank == 0 && printResults) {
                print_results(Lfull, "CholeskyL");
            }
        }

        if (validate) {
            std::vector<double> AorigFull =
                gatherMatrixToRoot(A_orig_local, dist.localRows, dist, false);
            int valid = 0;
            if (rank == 0) {
                if (!ompEnvSet) omp_set_num_threads(physicalThreads);
                printf("Validating result...\n");
                bool v = validateCholesky(Lfull, AorigFull, n, handle);
                if (v) {
                    printf("Validation: PASSED\n");
                } else {
                    printf("Validation: FAILED\n");
                }
                valid = v ? 1 : 0;
            }
            MPI_Bcast(&valid, 1, MPI_INT, 0, MPI_COMM_WORLD);
            if (!valid) ret = 1;
        }
    }

    if (aPinned) cudaCheck(cudaHostUnregister(A_local.data()), "unregister A_local");
    if (A_dev) cudaCheck(cudaFree(A_dev), "free A");
    cublasCheck(cublasDestroy(handle), "cublasDestroy");
    MPI_Comm_free(&nodeComm);
    MPI_Finalize();
    return ret;
}
