#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>

#include "../common/results_output.hpp"

// Generate pseudo-random values for matrix initialization
constexpr double getPseudoRndValue(const size_t N, const size_t i, const size_t j) noexcept {
    return (((i + 1) * (i + j + 1) * 1299709) % (N * N)) / static_cast<double>(N * N);
}

void initMatrix(std::vector<double>& mat, const size_t N) {
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            mat[i * N + j] = getPseudoRndValue(N, i, j);
        }
    }
}

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,       \
                    cudaGetErrorString(err));                                   \
            MPI_Abort(MPI_COMM_WORLD, 1);                                       \
        }                                                                       \
    } while (0)

#define TILE 32

// Tiled double-precision matrix multiplication on the GPU.
// A is (M x N), B is (N x N), C is (M x N).
__global__ void matmulKernel(const double* __restrict__ A,
                             const double* __restrict__ B,
                             double* __restrict__ C,
                             const size_t M, const size_t N) {
    __shared__ double As[TILE][TILE + 1];
    __shared__ double Bs[TILE][TILE + 1];

    const size_t i0 = static_cast<size_t>(blockIdx.y) * TILE;
    const size_t j0 = static_cast<size_t>(blockIdx.x) * TILE;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    double acc00 = 0.0, acc01 = 0.0, acc10 = 0.0, acc11 = 0.0;

    const size_t nTiles = (N + TILE - 1) / TILE;
    for (size_t t = 0; t < nTiles; ++t) {
        const size_t k0 = t * TILE;
        for (int r = 0; r < 2; ++r) {
            const size_t row = static_cast<size_t>(ty + r * 16);
            for (int c = 0; c < 2; ++c) {
                const size_t col = static_cast<size_t>(tx + c * 16);
                const size_t gi = i0 + row;
                const size_t gk = k0 + col;
                As[row][col] = (gi < M && gk < N) ? A[gi * N + gk] : 0.0;
                const size_t gbk = k0 + row;
                const size_t gj = j0 + col;
                Bs[row][col] = (gbk < N && gj < N) ? B[gbk * N + gj] : 0.0;
            }
        }
        __syncthreads();

        for (int k = 0; k < TILE; ++k) {
            const double a0 = As[ty][k];
            const double a1 = As[ty + 16][k];
            const double b0 = Bs[k][tx];
            const double b1 = Bs[k][tx + 16];
            acc00 += a0 * b0;
            acc01 += a0 * b1;
            acc10 += a1 * b0;
            acc11 += a1 * b1;
        }
        __syncthreads();
    }

    const size_t row0 = i0 + static_cast<size_t>(ty);
    const size_t row1 = row0 + 16;
    const size_t col0 = j0 + static_cast<size_t>(tx);
    const size_t col1 = col0 + 16;

    if (row0 < M) {
        if (col0 < N) C[row0 * N + col0] = acc00;
        if (col1 < N) C[row0 * N + col1] = acc01;
    }
    if (row1 < M) {
        if (col0 < N) C[row1 * N + col0] = acc10;
        if (col1 < N) C[row1 * N + col1] = acc11;
    }
}

// Simple validation: compute a single element and compare
bool validateResult(const std::vector<double>& A, const std::vector<double>& B,
                   const std::vector<double>& C, const size_t N) {
    constexpr size_t checkPoints[] = {0, 1, 2, 3, 4};
    constexpr int nChecks = 5;

    bool ok = true;
#pragma omp parallel for collapse(2) schedule(static) reduction(&&:ok)
    for (int pi = 0; pi < nChecks; ++pi) {
        for (int pj = 0; pj < nChecks; ++pj) {
            const size_t i = checkPoints[pi] % N;
            const size_t j = checkPoints[pj] % N;

            double expected = 0.0;
            for (size_t k = 0; k < N; ++k) {
                expected += A[i * N + k] * B[k * N + j];
            }

            const double actual = C[i * N + j];
            const double relError = std::abs((actual - expected) / (expected + 1e-10));

            if (relError > 1e-6) {
#pragma omp critical
                {
                    printf("Validation failed at (%zu, %zu): expected %.10f, got %.10f (error: %.10e)\n",
                           i, j, expected, actual, relError);
                }
                ok = false;
            }
        }
    }

    return ok;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Matrix size N (computes NxN * NxN) (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int nprocs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    size_t N = 512;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            N = static_cast<size_t>(atoi(argv[++i]));
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            if (rank == 0) {
                printUsage(argv[0]);
            }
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

    if (rank == 0) {
        printf("Matrix Multiplication Benchmark\n");
        printf("Matrix size: %zu x %zu\n", N, N);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Row partitioning across MPI ranks
    std::vector<int> counts, displs;
    if (rank == 0) {
        counts.resize(nprocs);
        displs.resize(nprocs);
    }
    const size_t baseRows = (nprocs > 0) ? (N / static_cast<size_t>(nprocs)) : 0;
    const size_t extraRows = (nprocs > 0) ? (N % static_cast<size_t>(nprocs)) : 0;
    if (rank == 0) {
        int offset = 0;
        for (int r = 0; r < nprocs; ++r) {
            const size_t c = baseRows + (static_cast<size_t>(r) < extraRows ? 1 : 0);
            counts[r] = static_cast<int>(c * N);
            displs[r] = offset;
            offset += counts[r];
        }
    }
    const size_t localRows = baseRows + (static_cast<size_t>(rank) < extraRows ? 1 : 0);
    const size_t localElems = localRows * N;

    // Allocate local matrices
    std::vector<double> A_local(localElems);
    std::vector<double> B(N * N);
    std::vector<double> C_local(localElems);

    std::vector<double> A_full, C_full;
    if (rank == 0) {
        A_full.resize(N * N);
        C_full.resize(N * N);
        printf("Initializing matrices...\n");
        initMatrix(A_full, N);
        initMatrix(B, N);
    }

    // Scatter rows of A from rank 0, broadcast B to all ranks
    MPI_Scatterv(rank == 0 ? A_full.data() : nullptr,
                 rank == 0 ? counts.data() : nullptr,
                 rank == 0 ? displs.data() : nullptr,
                 MPI_DOUBLE,
                 A_local.data(), static_cast<int>(localElems), MPI_DOUBLE,
                 0, MPI_COMM_WORLD);
    MPI_Bcast(B.data(), static_cast<int>(N * N), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Select a GPU (round-robin over available devices on the node)
    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount > 0) {
        CUDA_CHECK(cudaSetDevice(rank % deviceCount));
    }

    double* dA = nullptr;
    double* dB = nullptr;
    double* dC = nullptr;
    const bool doCompute = (localRows > 0 && N > 0);
    if (deviceCount > 0 && doCompute) {
        CUDA_CHECK(cudaMalloc(&dA, localElems * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&dB, N * N * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&dC, localElems * sizeof(double)));
    }

    if (rank == 0) {
        printf("Computing matrix multiplication...\n");
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    if (doCompute && deviceCount > 0) {
        CUDA_CHECK(cudaMemcpy(dA, A_local.data(), localElems * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, B.data(), N * N * sizeof(double), cudaMemcpyHostToDevice));

        const dim3 block(16, 16);
        const dim3 grid(static_cast<unsigned>((N + TILE - 1) / TILE),
                        static_cast<unsigned>((localRows + TILE - 1) / TILE));
        matmulKernel<<<grid, block>>>(dA, dB, dC, localRows, N);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(C_local.data(), dC, localElems * sizeof(double), cudaMemcpyDeviceToHost));
    } else if (doCompute) {
        for (size_t i = 0; i < localRows; ++i) {
            for (size_t j = 0; j < N; ++j) {
                double sum = 0.0;
                for (size_t k = 0; k < N; ++k) {
                    sum += A_local[i * N + k] * B[k * N + j];
                }
                C_local[i * N + j] = sum;
            }
        }
    }

    // Gather computed rows of C back to rank 0
    MPI_Gatherv(C_local.data(), static_cast<int>(localElems), MPI_DOUBLE,
                rank == 0 ? C_full.data() : nullptr,
                rank == 0 ? counts.data() : nullptr,
                rank == 0 ? displs.data() : nullptr,
                MPI_DOUBLE, 0, MPI_COMM_WORLD);

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    const long local_ms = duration.count();
    long max_ms = 0;
    MPI_Reduce(&local_ms, &max_ms, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    duration = std::chrono::milliseconds(max_ms);

    int exitCode = 0;
    if (rank == 0) {
        printf("Computation time: %ld ms\n", duration.count());

        double gflops = (2.0 * N * N * N) / (duration.count() / 1000.0) / 1e9;
        printf("Performance: %.3f GFLOPS\n", gflops);

        if (printResults) {
            print_results(C_full, "MatrixC");
        }

        if (validate) {
            printf("Validating result...\n");
            bool valid = validateResult(A_full, B, C_full, N);
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
                exitCode = 1;
            }
        }
    }

    if (dA) CUDA_CHECK(cudaFree(dA));
    if (dB) CUDA_CHECK(cudaFree(dB));
    if (dC) CUDA_CHECK(cudaFree(dC));

    MPI_Finalize();
    return exitCode;
}
