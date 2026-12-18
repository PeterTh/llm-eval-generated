#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "../common/results_output.hpp"

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                         \
                    cudaGetErrorString(err__), __FILE__, __LINE__);             \
            MPI_Abort(MPI_COMM_WORLD, 1);                                       \
        }                                                                       \
    } while (0)

#define CUBLAS_CHECK(call)                                                      \
    do {                                                                        \
        cublasStatus_t st__ = (call);                                           \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                    \
            fprintf(stderr, "cuBLAS error %d at %s:%d\n",                       \
                    (int)st__, __FILE__, __LINE__);                             \
            MPI_Abort(MPI_COMM_WORLD, 1);                                       \
        }                                                                       \
    } while (0)

namespace {

constexpr size_t BLOCK = 128;

// Blocked right-looking Cholesky decomposition distributed by block rows over
// MPI. The local matrix rows stay resident on the GPU; trailing updates use
// cuBLAS GEMM, panels and diagonal blocks use OpenMP on the host.
class DistributedCholesky {
  public:
    DistributedCholesky(size_t n, int rank, int size)
        : n_(n), rank_(rank), size_(size),
          nb_((n + BLOCK - 1) / BLOCK),
          row_start_(size_, 0), row_end_(size_, 0),
          block_start_(size_, 0), block_count_(size_, 0),
          block_owner_(nb_, 0) {
        size_t base = size_ > 0 ? nb_ / (size_t)size_ : 0;
        size_t rem = size_ > 0 ? nb_ % (size_t)size_ : 0;
        size_t cursor = 0;
        for (int r = 0; r < size_; ++r) {
            size_t cnt = base + ((size_t)r < rem ? 1 : 0);
            block_start_[r] = cursor;
            block_count_[r] = cnt;
            size_t rb0 = std::min(n_, cursor * BLOCK);
            size_t rb1 = std::min(n_, (cursor + cnt) * BLOCK);
            row_start_[r] = rb0;
            row_end_[r] = rb1;
            for (size_t b = cursor; b < cursor + cnt; ++b) {
                block_owner_[b] = r;
            }
            cursor += cnt;
        }
        r0_ = row_start_[rank_];
        r1_ = row_end_[rank_];
        local_rows_ = r1_ - r0_;
        local_bs_ = block_start_[rank_];
        local_bc_ = block_count_[rank_];
    }

    ~DistributedCholesky() {
        if (d_A_) cudaFree(d_A_);
        if (d_panel_) cudaFree(d_panel_);
    }

    void allocateAndUpload(const std::vector<double>& local_A) {
        size_t a_elems = local_rows_ * n_;
        if (a_elems == 0) a_elems = 1;
        CUDA_CHECK(cudaMalloc((void**)&d_A_, a_elems * sizeof(double)));
        if (local_rows_ > 0 && n_ > 0) {
            CUDA_CHECK(cudaMemcpy(d_A_, local_A.data(),
                                  local_rows_ * n_ * sizeof(double),
                                  cudaMemcpyHostToDevice));
        }
        size_t panel_elems = n_ * BLOCK;
        if (panel_elems == 0) panel_elems = BLOCK;
        CUDA_CHECK(cudaMalloc((void**)&d_panel_, panel_elems * sizeof(double)));
    }

    bool decompose(cublasHandle_t handle) {
        if (nb_ == 0) return true;

        std::vector<int> recvcounts(size_);
        std::vector<int> displs(size_);

        for (size_t kb = 0; kb < nb_; ++kb) {
            const size_t start = kb * BLOCK;
            const size_t b = std::min(BLOCK, n_ - start);
            const size_t end = start + b;
            const int owner = block_owner_[kb];

            std::vector<double> diag(b * b, 0.0);
            int fail_j = -1;

            if (rank_ == owner) {
                double* src = d_A_ + (start - r0_) * n_ + start;
                CUDA_CHECK(cudaMemcpy2D(diag.data(), b * sizeof(double),
                                        src, n_ * sizeof(double),
                                        b * sizeof(double), b,
                                        cudaMemcpyDeviceToHost));
                size_t local_fail_j = 0;
                bool ok = factorDiagonal(diag, b, local_fail_j);
                if (!ok) {
                    fail_j = (int)(start + local_fail_j);
                    printf("Error: Matrix is not positive definite at diagonal element %d\n",
                           fail_j);
                } else {
                    CUDA_CHECK(cudaMemcpy2D(src, n_ * sizeof(double),
                                            diag.data(), b * sizeof(double),
                                            b * sizeof(double), b,
                                            cudaMemcpyHostToDevice));
                }
            }

            int local_failed = (fail_j >= 0) ? 1 : 0;
            int global_failed = 0;
            MPI_Allreduce(&local_failed, &global_failed, 1, MPI_INT, MPI_MAX,
                          MPI_COMM_WORLD);
            if (global_failed) return false;

            MPI_Bcast(diag.data(), (int)(b * b), MPI_DOUBLE, owner, MPI_COMM_WORLD);

            if (end >= n_) continue;

            // Panel below the diagonal block for rows owned by this rank.
            const size_t p_rows_global = n_ - end;
            const size_t panel_start_row = std::max(r0_, end);
            const size_t panel_rows = (r1_ > panel_start_row)
                                          ? (r1_ - panel_start_row)
                                          : 0;
            std::vector<double> local_panel(panel_rows * b, 0.0);

            if (panel_rows > 0) {
                double* src = d_A_ + (panel_start_row - r0_) * n_ + start;
                CUDA_CHECK(cudaMemcpy2D(local_panel.data(), b * sizeof(double),
                                        src, n_ * sizeof(double),
                                        b * sizeof(double), panel_rows,
                                        cudaMemcpyDeviceToHost));

                // Solve X * L11^T = A_panel; rows are independent -> OpenMP.
                #pragma omp parallel for schedule(static)
                for (long long rr = 0; rr < (long long)panel_rows; ++rr) {
                    double* row = local_panel.data() + (size_t)rr * b;
                    for (size_t j = 0; j < b; ++j) {
                        double sum = 0.0;
                        for (size_t k = 0; k < j; ++k) {
                            sum += row[k] * diag[j * b + k];
                        }
                        row[j] = (row[j] - sum) / diag[j * b + j];
                    }
                }

                CUDA_CHECK(cudaMemcpy2D(src, n_ * sizeof(double),
                                        local_panel.data(), b * sizeof(double),
                                        b * sizeof(double), panel_rows,
                                        cudaMemcpyHostToDevice));
            }

            // Gather the full panel (rows end..n-1) on every rank.
            std::vector<double> panel(p_rows_global * b, 0.0);
            for (int r = 0; r < size_; ++r) {
                size_t rs = row_start_[r];
                size_t re = row_end_[r];
                size_t pr0 = std::max(rs, end);
                size_t cnt = (re > pr0) ? (re - pr0) : 0;
                recvcounts[r] = (int)(cnt * b);
                displs[r] = (int)((pr0 > end ? pr0 - end : 0) * b);
            }
            MPI_Allgatherv(local_panel.empty() ? nullptr : local_panel.data(),
                           (int)(panel_rows * b), MPI_DOUBLE,
                           panel.data(), recvcounts.data(), displs.data(),
                           MPI_DOUBLE, MPI_COMM_WORLD);

            CUDA_CHECK(cudaMemcpy(d_panel_, panel.data(),
                                  p_rows_global * b * sizeof(double),
                                  cudaMemcpyHostToDevice));

            // Trailing update via cuBLAS GEMM on the owned row blocks.
            for (size_t ib = local_bs_; ib < local_bs_ + local_bc_; ++ib) {
                if (ib <= kb) continue;
                const size_t row_start = ib * BLOCK;
                const size_t row_end = std::min(n_, row_start + BLOCK);
                const size_t local_row_off = row_start - r0_;
                const size_t r_rows = row_end - row_start;
                const size_t c_cols = row_end - end;

                double* C = d_A_ + local_row_off * n_ + end;
                const double* Aarg = d_panel_;
                const double* Barg = d_panel_ + (row_start - end) * b;

                // Row-major update C -= L_rows * L_cols^T expressed as
                // column-major GEMM: C^T -= L_cols * L_rows^T.
                const double alpha = -1.0;
                const double beta = 1.0;
                CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                         (int)c_cols, (int)r_rows, (int)b,
                                         &alpha, Aarg, (int)b,
                                         Barg, (int)b,
                                         &beta, C, (int)n_));
            }
        }
        return true;
    }

    void copyLocalToHost(std::vector<double>& local_L) const {
        size_t elems = local_rows_ * n_;
        local_L.assign(elems > 0 ? elems : 1, 0.0);
        if (elems > 0) {
            CUDA_CHECK(cudaMemcpy(local_L.data(), d_A_,
                                  elems * sizeof(double),
                                  cudaMemcpyDeviceToHost));
        }
    }

    const std::vector<size_t>& rowStart() const { return row_start_; }
    const std::vector<size_t>& rowEnd() const { return row_end_; }

  private:
    static bool factorDiagonal(std::vector<double>& D, size_t b,
                               size_t& fail_j) {
        for (size_t j = 0; j < b; ++j) {
            double sum = 0.0;
            for (size_t k = 0; k < j; ++k) {
                sum += D[j * b + k] * D[j * b + k];
            }
            const double val = D[j * b + j] - sum;
            if (val <= 0.0) {
                fail_j = j;
                return false;
            }
            const double ljj = std::sqrt(val);
            D[j * b + j] = ljj;

            #pragma omp parallel for schedule(static) if (b - j > 32)
            for (long long ii = (long long)j + 1; ii < (long long)b; ++ii) {
                const size_t i = (size_t)ii;
                double s = 0.0;
                for (size_t k = 0; k < j; ++k) {
                    s += D[i * b + k] * D[j * b + k];
                }
                D[i * b + j] = (D[i * b + j] - s) / ljj;
            }
        }
        return true;
    }

    size_t n_;
    int rank_;
    int size_;
    size_t nb_;
    std::vector<size_t> row_start_;
    std::vector<size_t> row_end_;
    std::vector<size_t> block_start_;
    std::vector<size_t> block_count_;
    std::vector<int> block_owner_;
    size_t r0_ = 0, r1_ = 0;
    size_t local_rows_ = 0;
    size_t local_bs_ = 0, local_bc_ = 0;
    double* d_A_ = nullptr;
    double* d_panel_ = nullptr;
};

} // namespace

// Generate the positive definite matrix rows owned by this rank.
// Element-wise results are bit-identical to the sequential generator.
void generatePositiveDefiniteMatrixLocal(std::vector<double>& local_A,
                                         const size_t n,
                                         const size_t r0,
                                         const size_t r1) {
    const size_t local_rows = (r1 > r0) ? (r1 - r0) : 0;
    local_A.assign(local_rows * n, 0.0);
    if (n == 0 || local_rows == 0) return;

    std::vector<double> B(n * n);
    unsigned int seed = 42;
    for (size_t i = 0; i < n * n; ++i) {
        B[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
    }

    #pragma omp parallel for schedule(static)
    for (long long ll = 0; ll < (long long)local_rows; ++ll) {
        const size_t ii = (size_t)ll;
        const size_t i = r0 + ii;
        const double* Bi = B.data() + i * n;
        double* Ai = local_A.data() + ii * n;
        for (size_t j = 0; j < n; ++j) {
            const double* Bj = B.data() + j * n;
            double sum = 0.0;
            for (size_t k = 0; k < n; ++k) {
                sum += Bi[k] * Bj[k];
            }
            Ai[j] = sum;
        }
        Ai[i] += (double)n;
    }
}

bool validateCholesky(const std::vector<double>& L, const std::vector<double>& A_orig, const size_t n) {
    // Validate by computing L * L^T and comparing with original matrix

    std::vector<double> reconstructed(n * n);

    // Compute L * L^T
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double sum = 0.0;
            for (size_t k = 0; k < n; ++k) {
                sum += L[i * n + k] * L[j * n + k];
            }
            reconstructed[i * n + j] = sum;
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

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    size_t n = 512;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments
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

    // Select a GPU for this rank (share devices within a node).
    MPI_Comm local_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0,
                        MPI_INFO_NULL, &local_comm);
    int local_rank = 0;
    MPI_Comm_rank(local_comm, &local_rank);
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count > 0) {
        CUDA_CHECK(cudaSetDevice(local_rank % device_count));
    }

    if (rank == 0) {
        printf("Cholesky Decomposition Benchmark\n");
        printf("Matrix size: %zu x %zu\n", n, n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    DistributedCholesky dist(n, rank, size);

    // Generate world_size copies of B in parallel on each rank, keeping only
    // the owned rows of A (and A_orig when validation is requested).
    std::vector<double> local_A;
    if (rank == 0) printf("Generating positive definite matrix...\n");
    generatePositiveDefiniteMatrixLocal(local_A, n, dist.rowStart()[rank],
                                        dist.rowEnd()[rank]);
    std::vector<double> local_A_orig;
    if (validate) local_A_orig = local_A;

    dist.allocateAndUpload(local_A);
    { std::vector<double>().swap(local_A); }

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    if (rank == 0) printf("Computing Cholesky decomposition...\n");

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();
    bool success = dist.decompose(handle);
    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();

    if (!success) {
        if (rank == 0) printf("Cholesky decomposition failed\n");
        cublasDestroy(handle);
        MPI_Comm_free(&local_comm);
        MPI_Finalize();
        return 1;
    }

    if (rank == 0) {
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        double seconds = std::chrono::duration_cast<std::chrono::duration<double>>(end - start).count();
        printf("Computation time: %ld ms\n", duration.count());
        double ops = (double)n * n * n / 3.0;
        double gflops = (seconds > 1e-12) ? (ops / seconds / 1e9) : 0.0;
        printf("Performance: %.3f GFLOPS\n", gflops);
    }

    // Gather distributed L (and original A for validation) on rank 0.
    std::vector<int> recvcounts(size), displs(size);
    const size_t total_elems = n * n;
    for (int r = 0; r < size; ++r) {
        size_t rows = dist.rowEnd()[r] - dist.rowStart()[r];
        recvcounts[r] = (int)(rows * n);
        displs[r] = (int)(dist.rowStart()[r] * n);
    }

    std::vector<double> fullL;
    if (printResults || validate) {
        std::vector<double> local_L;
        dist.copyLocalToHost(local_L);
        if (rank == 0) fullL.resize(total_elems);
        MPI_Gatherv(local_L.data(), recvcounts[rank], MPI_DOUBLE,
                    rank == 0 ? fullL.data() : nullptr,
                    recvcounts.data(), displs.data(), MPI_DOUBLE,
                    0, MPI_COMM_WORLD);
    }

    std::vector<double> fullA_orig;
    if (validate) {
        if (rank == 0) fullA_orig.resize(total_elems);
        MPI_Gatherv(local_A_orig.empty() ? nullptr : local_A_orig.data(),
                    recvcounts[rank], MPI_DOUBLE,
                    rank == 0 ? fullA_orig.data() : nullptr,
                    recvcounts.data(), displs.data(), MPI_DOUBLE,
                    0, MPI_COMM_WORLD);
    }

    cublasDestroy(handle);
    MPI_Comm_free(&local_comm);

    int exit_code = 0;
    if (rank == 0) {
        // Zero the upper triangular part, matching the sequential semantics.
        if ((printResults || validate) && total_elems > 0) {
            #pragma omp parallel for schedule(static)
            for (long long ii = 0; ii < (long long)n; ++ii) {
                const size_t i = (size_t)ii;
                for (size_t j = i + 1; j < n; ++j) {
                    fullL[i * n + j] = 0.0;
                }
            }
        }

        if (printResults) {
            print_results(fullL, "CholeskyL");
        }

        if (validate) {
            printf("Validating result...\n");
            bool valid = validateCholesky(fullL, fullA_orig, n);
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
                exit_code = 1;
            }
        }
    }

    MPI_Finalize();
    return exit_code;
}
