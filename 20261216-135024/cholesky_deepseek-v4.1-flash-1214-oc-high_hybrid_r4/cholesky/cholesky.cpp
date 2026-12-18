#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "../common/results_output.hpp"

#define CHECK_CUDA(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

#define CHECK_CUBLAS(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error at %s:%d: %d\n", __FILE__, __LINE__, (int)_s); \
        exit(1); \
    } \
} while (0)

static const size_t CHOL_BLOCK = 128;

// Advance the 32-bit LCG state used by glibc rand_r by `steps` iterations.
static inline uint32_t lcg_advance(uint32_t state, uint64_t steps) {
    uint32_t A = 1u, C = 0u;
    uint32_t ba = 1103515245u, bc = 12345u;
    while (steps != 0) {
        if (steps & 1u) {
            C = ba * C + bc;
            A = ba * A;
        }
        bc = ba * bc + bc;
        ba = ba * ba;
        steps >>= 1;
    }
    return A * state + C;
}

// Deterministic generation of B identical to the original sequential rand_r loop.
static void generateRandomMatrix(std::vector<double>& B, const size_t n) {
    const size_t total = n * n;
    B.resize(total);
    const size_t chunk = 8192;
    const size_t nchunks = (total + chunk - 1) / chunk;
    #pragma omp parallel for schedule(static)
    for (size_t c = 0; c < nchunks; ++c) {
        const size_t lo = c * chunk;
        const size_t hi = std::min(total, lo + chunk);
        unsigned int seed = lcg_advance(42u, 3ull * (uint64_t)lo);
        for (size_t idx = lo; idx < hi; ++idx) {
            B[idx] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
        }
    }
}

static void row_range(int rank, int nprocs, size_t n, size_t& rs, size_t& re) {
    rs = (size_t)rank * n / (size_t)nprocs;
    re = (size_t)(rank + 1) * n / (size_t)nprocs;
}

static void zeroUpperLocal(std::vector<double>& local, size_t n,
                           size_t row_start, size_t numrows) {
    #pragma omp parallel for schedule(static)
    for (size_t li = 0; li < numrows; ++li) {
        const size_t gi = row_start + li;
        if (gi + 1 < n) {
            std::memset(&local[li * n + gi + 1], 0, (n - gi - 1) * sizeof(double));
        }
    }
}

static void gatherMatrix(const std::vector<double>& local, std::vector<double>& full,
                         size_t n, int rank, int nprocs, MPI_Comm comm) {
    std::vector<int> counts(nprocs), displs(nprocs);
    int total = 0;
    for (int r = 0; r < nprocs; ++r) {
        size_t rs, re;
        row_range(r, nprocs, n, rs, re);
        counts[r] = (int)((re - rs) * n);
        displs[r] = total;
        total += counts[r];
    }
    std::vector<double> recvbuf;
    if (rank == 0) recvbuf.resize((size_t)total);
    MPI_Gatherv(local.empty() ? nullptr : local.data(),
                (int)(local.size()),
                MPI_DOUBLE,
                rank == 0 ? recvbuf.data() : nullptr,
                counts.data(), displs.data(), MPI_DOUBLE, 0, comm);
    if (rank == 0) full.swap(recvbuf);
}

// Generate a symmetric positive definite matrix distributed across ranks using GPU GEMM.
static void generatePositiveDefiniteMatrixDistributed(
        size_t n, int rank, int nprocs,
        size_t row_start, size_t numrows,
        double* devA, cublasHandle_t handle,
        std::vector<double>& A_local) {

    std::vector<double> B;
    generateRandomMatrix(B, n);

    double* devB = nullptr;
    CHECK_CUDA(cudaMalloc(&devB, n * n * sizeof(double)));
    CHECK_CUDA(cudaMemcpy(devB, B.data(), n * n * sizeof(double), cudaMemcpyHostToDevice));

    B.clear();
    B.shrink_to_fit();

    double* Bown = devB + row_start * n;
    const double alpha = 1.0, beta = 0.0;
    CHECK_CUBLAS(cublasDgemm(handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        (int)n, (int)numrows, (int)n,
        &alpha,
        devB, (int)n,
        Bown, (int)n,
        &beta,
        devA, (int)n));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaFree(devB));

    A_local.resize(numrows * n);
    if (numrows > 0) {
        CHECK_CUDA(cudaMemcpy(A_local.data(), devA, numrows * n * sizeof(double),
                              cudaMemcpyDeviceToHost));
        #pragma omp parallel for schedule(static)
        for (size_t li = 0; li < numrows; ++li) {
            A_local[li * n + (row_start + li)] += (double)n;
        }
        CHECK_CUDA(cudaMemcpy(devA, A_local.data(), numrows * n * sizeof(double),
                              cudaMemcpyHostToDevice));
    }
    (void)rank; (void)nprocs;
}

static bool validateCholesky(const std::vector<double>& L, const std::vector<double>& A_orig, const size_t n) {
    std::vector<double> reconstructed(n * n);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double sum = 0.0;
            for (size_t k = 0; k < n; ++k) {
                sum += L[i * n + k] * L[j * n + k];
            }
            reconstructed[i * n + j] = sum;
        }
    }
    double maxError = 0.0;
    double relError = 0.0;
    #pragma omp parallel for schedule(static) reduction(max:maxError,relError)
    for (size_t i = 0; i < n * n; ++i) {
        const double error = fabs(reconstructed[i] - A_orig[i]);
        maxError = std::max(maxError, error);
        const double rel = error / (fabs(A_orig[i]) + 1e-10);
        relError = std::max(relError, rel);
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
    int rank = 0, nprocs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    size_t n = 512;
    bool validate = false;
    bool printResults = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n = atoi(argv[++i]);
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

    int devCount = 0;
    CHECK_CUDA(cudaGetDeviceCount(&devCount));
    if (devCount <= 0) {
        if (rank == 0) fprintf(stderr, "No CUDA device available\n");
        MPI_Finalize();
        return 1;
    }
    CHECK_CUDA(cudaSetDevice(rank % devCount));

    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));

    size_t row_start, row_end;
    row_range(rank, nprocs, n, row_start, row_end);
    const size_t numrows = row_end - row_start;

    if (rank == 0) {
        printf("Cholesky Decomposition Benchmark\n");
        printf("Matrix size: %zu x %zu\n", n, n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Generating positive definite matrix...\n");
        fflush(stdout);
    }

    double* devA = nullptr;
    const size_t devA_elems = std::max<size_t>(1, numrows * n);
    CHECK_CUDA(cudaMalloc(&devA, devA_elems * sizeof(double)));

    std::vector<double> A_local;
    generatePositiveDefiniteMatrixDistributed(n, rank, nprocs, row_start, numrows,
                                              devA, handle, A_local);

    std::vector<double> A_orig;
    if (validate) {
        gatherMatrix(A_local, A_orig, n, rank, nprocs, MPI_COMM_WORLD);
    }
    A_local.clear();
    A_local.shrink_to_fit();

    // Device panel buffer and host-side communication buffers.
    const size_t max_b = std::min(CHOL_BLOCK, n);
    double* devP = nullptr;
    CHECK_CUDA(cudaMalloc(&devP, std::max<size_t>(1, n * max_b) * sizeof(double)));
    std::vector<double> hostPanel(n * max_b);
    std::vector<double> hostSend(std::max<size_t>(1, numrows * max_b));
    std::vector<double> hostA(numrows * n);

    if (rank == 0) {
        printf("Computing Cholesky decomposition...\n");
        fflush(stdout);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    bool success = true;
    // Local copies for direct use inside decomposition loops.
    std::vector<double> localResult(numrows * n);

    // Main blocked right-looking Cholesky loop.
    {
        std::vector<int> counts(nprocs), displs(nprocs);
        std::vector<double> hostDiag(max_b * max_b);
        double* devL = nullptr;
        CHECK_CUDA(cudaMalloc(&devL, std::max<size_t>(1, max_b * max_b) * sizeof(double)));

        for (size_t k = 0; k < n && success; k += CHOL_BLOCK) {
            const size_t b = std::min(CHOL_BLOCK, n - k);
            const size_t kb = k + b;

            // Gather the diagonal block rows [k, kb) into hostDiag on rank 0.
            int total = 0;
            for (int r = 0; r < nprocs; ++r) {
                size_t rs, re;
                row_range(r, nprocs, n, rs, re);
                size_t a = std::max(rs, k);
                size_t c = std::min(re, kb);
                size_t cnt = (c > a) ? (c - a) : 0;
                counts[r] = (int)(cnt * b);
                displs[r] = total;
                total += (int)(cnt * b);
            }
            size_t da = std::max(row_start, k);
            size_t dc = std::min(row_end, kb);
            size_t diag_rows = (dc > da) ? (dc - da) : 0;
            if (diag_rows > 0) {
                double* src = devA + (da - row_start) * n + k;
                CHECK_CUDA(cudaMemcpy2D(hostSend.data(), b * sizeof(double),
                                        src, n * sizeof(double),
                                        b * sizeof(double), diag_rows,
                                        cudaMemcpyDeviceToHost));
            }
            MPI_Gatherv(hostSend.data(), (int)(diag_rows * b), MPI_DOUBLE,
                        rank == 0 ? hostDiag.data() : nullptr,
                        counts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

            int ok = 1;
            if (rank == 0) {
                std::vector<double> colvals(b);
                bool ok_local = true;
                for (size_t j = 0; j < b && ok_local; ++j) {
                    const double dval = hostDiag[j * b + j];
                    if (dval <= 0.0) {
                        printf("Error: Matrix is not positive definite at diagonal element %zu\n", k + j);
                        ok_local = false;
                        break;
                    }
                    const double d = std::sqrt(dval);
                    hostDiag[j * b + j] = d;
                    const double inv = 1.0 / d;
                    for (size_t i = j + 1; i < b; ++i) {
                        hostDiag[i * b + j] *= inv;
                    }
                    for (size_t c = j + 1; c < b; ++c) {
                        colvals[c] = hostDiag[c * b + j];
                    }
                    for (size_t i = j + 1; i < b; ++i) {
                        const double lij = hostDiag[i * b + j];
                        double* row = &hostDiag[i * b];
                        for (size_t c = j + 1; c <= i; ++c) {
                            row[c] -= lij * colvals[c];
                        }
                    }
                }
                ok = ok_local ? 1 : 0;
            }
            MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
            if (!ok) { success = false; break; }
            MPI_Bcast(hostDiag.data(), (int)(b * b), MPI_DOUBLE, 0, MPI_COMM_WORLD);

            // Store diagonal block rows owned by this rank.
            if (diag_rows > 0) {
                double* dst = devA + (da - row_start) * n + k;
                const double* src = hostDiag.data() + (da - k) * b;
                CHECK_CUDA(cudaMemcpy2D(dst, n * sizeof(double),
                                        src, b * sizeof(double),
                                        b * sizeof(double), diag_rows,
                                        cudaMemcpyHostToDevice));
            }

            // Update rows below the diagonal block: L21 = A21 * L11^{-T} via TRSM.
            size_t ba = std::max(row_start, kb);
            size_t below_rows = (row_end > ba) ? (row_end - ba) : 0;
            if (below_rows > 0) {
                CHECK_CUDA(cudaMemcpy(devL, hostDiag.data(), b * b * sizeof(double),
                                      cudaMemcpyHostToDevice));
                double* Bptr = devA + (ba - row_start) * n + k;
                const double alpha = 1.0;
                CHECK_CUBLAS(cublasDtrsm(handle,
                    CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER,
                    CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                    (int)b, (int)below_rows,
                    &alpha,
                    devL, (int)b,
                    Bptr, (int)n));
            }

            const size_t N = n - kb;
            if (N > 0) {
                // All-gather L21 rows [kb, n) across ranks.
                int total_l21 = 0;
                for (int r = 0; r < nprocs; ++r) {
                    size_t rs, re;
                    row_range(r, nprocs, n, rs, re);
                    size_t a = std::max(rs, kb);
                    size_t cnt = (re > a) ? (re - a) : 0;
                    counts[r] = (int)(cnt * b);
                    displs[r] = total_l21;
                    total_l21 += (int)(cnt * b);
                }
                if (below_rows > 0) {
                    double* src = devA + (ba - row_start) * n + k;
                    CHECK_CUDA(cudaMemcpy2D(hostSend.data(), b * sizeof(double),
                                            src, n * sizeof(double),
                                            b * sizeof(double), below_rows,
                                            cudaMemcpyDeviceToHost));
                }
                MPI_Allgatherv(hostSend.data(), (int)(below_rows * b), MPI_DOUBLE,
                               hostPanel.data(), counts.data(), displs.data(),
                               MPI_DOUBLE, MPI_COMM_WORLD);

                CHECK_CUDA(cudaMemcpy(devP, hostPanel.data(),
                                      N * b * sizeof(double),
                                      cudaMemcpyHostToDevice));

                // Trailing update: A[i, j] -= L21[i,:] * L21[j,:]^T.
                if (below_rows > 0) {
                    const size_t M = below_rows;
                    double* Cptr = devA + (ba - row_start) * n + kb;
                    double* Bptr = devP + (ba - kb) * b;
                    double* Dptr = devP;
                    const double alpha = -1.0, beta = 1.0;
                    CHECK_CUBLAS(cublasDgemm(handle,
                        CUBLAS_OP_T, CUBLAS_OP_N,
                        (int)N, (int)M, (int)b,
                        &alpha,
                        Dptr, (int)b,
                        Bptr, (int)b,
                        &beta,
                        Cptr, (int)n));
                }
            }
        }
        CHECK_CUDA(cudaFree(devL));
        if (success) {
            CHECK_CUDA(cudaDeviceSynchronize());
            if (numrows > 0) {
                CHECK_CUDA(cudaMemcpy(localResult.data(), devA,
                                      numrows * n * sizeof(double),
                                      cudaMemcpyDeviceToHost));
            }
            zeroUpperLocal(localResult, n, row_start, numrows);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    if (!success) {
        if (rank == 0) printf("Cholesky decomposition failed\n");
        CHECK_CUDA(cudaFree(devA));
        CHECK_CUDA(cudaFree(devP));
        CHECK_CUBLAS(cublasDestroy(handle));
        MPI_Finalize();
        return 1;
    }

    std::vector<double> A_full;
    gatherMatrix(localResult, A_full, n, rank, nprocs, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Computation time: %ld ms\n", duration.count());
        double ops = (double)n * n * n / 3.0;
        double gflops = ops / (duration.count() / 1000.0) / 1e9;
        printf("Performance: %.3f GFLOPS\n", gflops);

        if (printResults) {
            print_results(A_full, "CholeskyL");
        }

        if (validate) {
            printf("Validating result...\n");
            bool valid = validateCholesky(A_full, A_orig, n);
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
            }
            CHECK_CUDA(cudaFree(devA));
            CHECK_CUDA(cudaFree(devP));
            CHECK_CUBLAS(cublasDestroy(handle));
            MPI_Finalize();
            return valid ? 0 : 1;
        }
    }

    CHECK_CUDA(cudaFree(devA));
    CHECK_CUDA(cudaFree(devP));
    CHECK_CUBLAS(cublasDestroy(handle));
    MPI_Finalize();
    return 0;
}
