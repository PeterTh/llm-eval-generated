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

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,    \
                    cudaGetErrorString(err));                                   \
            MPI_Abort(MPI_COMM_WORLD, 1);                                       \
        }                                                                       \
    } while (0)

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

constexpr int TILE = 32;
constexpr int BLOCK = 16;

__global__ void matmulKernel(const double* __restrict__ A,
                             const double* __restrict__ B,
                             double* __restrict__ C,
                             const int N,
                             const int rows) {
    __shared__ double As[TILE][TILE + 1];
    __shared__ double Bs[TILE][TILE + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * BLOCK + tx;
    const int rowTile = blockIdx.y * TILE;
    const int colTile = blockIdx.x * TILE;

    double acc[2][2] = {{0.0, 0.0}, {0.0, 0.0}};

    for (int kBase = 0; kBase < N; kBase += TILE) {
        #pragma unroll
        for (int t = tid; t < TILE * TILE; t += BLOCK * BLOCK) {
            const int r = t / TILE;
            const int c = t % TILE;
            const int aRow = rowTile + r;
            const int aCol = kBase + c;
            As[r][c] = (aRow < rows && aCol < N) ? A[static_cast<size_t>(aRow) * N + aCol] : 0.0;
            const int bRow = kBase + r;
            const int bCol = colTile + c;
            Bs[r][c] = (bRow < N && bCol < N) ? B[static_cast<size_t>(bRow) * N + bCol] : 0.0;
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            const double a0 = As[ty][k];
            const double a1 = As[ty + BLOCK][k];
            const double b0 = Bs[k][tx];
            const double b1 = Bs[k][tx + BLOCK];
            acc[0][0] += a0 * b0;
            acc[0][1] += a0 * b1;
            acc[1][0] += a1 * b0;
            acc[1][1] += a1 * b1;
        }
        __syncthreads();
    }

    const int cRow0 = rowTile + ty;
    const int cRow1 = rowTile + ty + BLOCK;
    const int cCol0 = colTile + tx;
    const int cCol1 = colTile + tx + BLOCK;

    if (cRow0 < rows) {
        if (cCol0 < N) C[static_cast<size_t>(cRow0) * N + cCol0] = acc[0][0];
        if (cCol1 < N) C[static_cast<size_t>(cRow0) * N + cCol1] = acc[0][1];
    }
    if (cRow1 < rows) {
        if (cCol0 < N) C[static_cast<size_t>(cRow1) * N + cCol0] = acc[1][0];
        if (cCol1 < N) C[static_cast<size_t>(cRow1) * N + cCol1] = acc[1][1];
    }
}

// Multiply A (full NxN) by B (full NxN), computing only rows [rowStart, rowStart+rows)
// into C (rows x N). Uses CUDA on the device assigned to this rank.
void matrixMultiply(const std::vector<double>& A, const std::vector<double>& B,
                    std::vector<double>& C, const size_t N,
                    const size_t rowStart, const size_t rows) {
    if (rows == 0 || N == 0) return;

    const int n = static_cast<int>(N);
    const int r = static_cast<int>(rows);

    double* dA = nullptr;
    double* dB = nullptr;
    double* dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, rows * N * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dB, N * N * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dC, rows * N * sizeof(double)));

    CUDA_CHECK(cudaMemcpy(dA, A.data() + rowStart * N, rows * N * sizeof(double),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, B.data(), N * N * sizeof(double),
                          cudaMemcpyHostToDevice));

    const dim3 block(BLOCK, BLOCK);
    const dim3 grid(static_cast<unsigned>((N + TILE - 1) / TILE),
                    static_cast<unsigned>((rows + TILE - 1) / TILE));
    matmulKernel<<<grid, block>>>(dA, dB, dC, n, r);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(C.data(), dC, rows * N * sizeof(double),
                          cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
}

// Simple validation: compute a single element and compare
bool validateResult(const std::vector<double>& A, const std::vector<double>& B,
                   const std::vector<double>& C, const size_t N) {
    // Check a few random positions
    constexpr size_t checkPoints[] = {0, 1, 2, 3, 4};

    for (size_t pi = 0; pi < 5; ++pi) {
        for (size_t pj = 0; pj < 5; ++pj) {
            const size_t i = checkPoints[pi] % N;
            const size_t j = checkPoints[pj] % N;

            double expected = 0.0;
            for (size_t k = 0; k < N; ++k) {
                expected += A[i * N + k] * B[k * N + j];
            }

            const double actual = C[i * N + j];
            const double relError = std::abs((actual - expected) / (expected + 1e-10));

            if (relError > 1e-6) {
                printf("Validation failed at (%zu, %zu): expected %.10f, got %.10f (error: %.10e)\n",
                       i, j, expected, actual, relError);
                return false;
            }
        }
    }

    return true;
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
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Assign one GPU per rank within each shared-memory domain
    MPI_Comm localComm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &localComm);
    int localRank = 0;
    MPI_Comm_rank(localComm, &localRank);
    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    int device = (deviceCount > 0) ? (localRank % deviceCount) : 0;
    CUDA_CHECK(cudaSetDevice(device));

    size_t N = 512;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            N = atoi(argv[++i]);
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

    // Distribute rows across MPI ranks
    const size_t base = N / static_cast<size_t>(size);
    const size_t rem = N % static_cast<size_t>(size);
    const size_t rowStart = static_cast<size_t>(rank) * base +
                            (static_cast<size_t>(rank) < rem ? static_cast<size_t>(rank) : rem);
    const size_t rows = base + (static_cast<size_t>(rank) < rem ? 1 : 0);

    if (rank == 0) {
        printf("Matrix Multiplication Benchmark\n");
        printf("Matrix size: %zu x %zu\n", N, N);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Allocate matrices
    std::vector<double> A(N * N);
    std::vector<double> B(N * N);
    std::vector<double> Clocal(rows * N);
    std::vector<double> C;

    // Initialize matrices
    if (rank == 0) printf("Initializing matrices...\n");
    initMatrix(A, N);
    initMatrix(B, N);

    // Perform matrix multiplication
    if (rank == 0) printf("Computing matrix multiplication...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    matrixMultiply(A, B, Clocal, N, rowStart, rows);

    auto end = std::chrono::high_resolution_clock::now();
    MPI_Barrier(MPI_COMM_WORLD);
    long localDuration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    long duration = 0;
    MPI_Reduce(&localDuration, &duration, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    // Gather result rows to rank 0
    std::vector<int> counts;
    std::vector<int> displs;
    if (rank == 0) {
        counts.resize(size);
        displs.resize(size);
        for (int p = 0; p < size; ++p) {
            const size_t pbase = N / static_cast<size_t>(size);
            const size_t prem = N % static_cast<size_t>(size);
            const size_t pstart = static_cast<size_t>(p) * pbase +
                                  (static_cast<size_t>(p) < prem ? static_cast<size_t>(p) : prem);
            const size_t prows = pbase + (static_cast<size_t>(p) < prem ? 1 : 0);
            counts[p] = static_cast<int>(prows * N);
            displs[p] = static_cast<int>(pstart * N);
        }
        C.resize(N * N);
    }
    const int localCount = static_cast<int>(rows * N);
    MPI_Gatherv(Clocal.data(), localCount, MPI_DOUBLE,
                rank == 0 ? C.data() : nullptr,
                rank == 0 ? counts.data() : nullptr,
                rank == 0 ? displs.data() : nullptr,
                MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Computation time: %ld ms\n", duration);

        // Calculate GFLOPS
        double gflops = (2.0 * N * N * N) / (duration / 1000.0) / 1e9;
        printf("Performance: %.3f GFLOPS\n", gflops);

        // Print results for external validation
        if (printResults) {
            print_results(C, "MatrixC");
        }
    }

    int valid = 1;
    if (validate) {
        if (rank == 0) {
            printf("Validating result...\n");
            valid = validateResult(A, B, C, N) ? 1 : 0;
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
            }
        }
        MPI_Bcast(&valid, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }

    MPI_Comm_free(&localComm);
    MPI_Finalize();
    return (validate && !valid) ? 1 : 0;
}
