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

void initMatrix(std::vector<double>& mat, const size_t N, const size_t rowStart, const size_t rows) {
    mat.resize(rows * N);
#pragma omp parallel for collapse(2) schedule(static)
    for (size_t ii = 0; ii < rows; ++ii) {
        for (size_t j = 0; j < N; ++j) {
            const size_t i = rowStart + ii;
            mat[ii * N + j] = getPseudoRndValue(N, i, j);
        }
    }
}

template <bool ExactOrder>
__global__ void matmulKernel(const double* __restrict__ A,
                             const double* __restrict__ B,
                             double* __restrict__ C,
                             int M, int N) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 16;
    constexpr int THREAD_TILE = 4;

    __shared__ double As[BM][BK + 1];
    __shared__ double Bs[BK][BN + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 16 + tx;
    const int blockRow = blockIdx.y * BM;
    const int blockCol = blockIdx.x * BN;

    double acc[THREAD_TILE][THREAD_TILE] = {};

    for (int k0 = 0; k0 < N; k0 += BK) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int idx = tid + l * 256;
            const int r = idx / BK;
            const int c = idx % BK;
            const int gr = blockRow + r;
            const int gc = k0 + c;
            As[r][c] = (gr < M && gc < N)
                           ? A[static_cast<size_t>(gr) * static_cast<size_t>(N) + static_cast<size_t>(gc)]
                           : 0.0;
        }
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int idx = tid + l * 256;
            const int r = idx / BN;
            const int c = idx % BN;
            const int gr = k0 + r;
            const int gc = blockCol + c;
            Bs[r][c] = (gr < N && gc < N)
                           ? B[static_cast<size_t>(gr) * static_cast<size_t>(N) + static_cast<size_t>(gc)]
                           : 0.0;
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < BK; k += 2) {
            double a0[THREAD_TILE], b0[THREAD_TILE];
            double a1[THREAD_TILE], b1[THREAD_TILE];
#pragma unroll
            for (int m = 0; m < THREAD_TILE; ++m) {
                a0[m] = As[ty + m * 16][k];
                a1[m] = As[ty + m * 16][k + 1];
            }
#pragma unroll
            for (int n = 0; n < THREAD_TILE; ++n) {
                b0[n] = Bs[k][tx + n * 16];
                b1[n] = Bs[k + 1][tx + n * 16];
            }
            if constexpr (!ExactOrder) {
#pragma unroll
                for (int m = 0; m < THREAD_TILE; ++m) {
#pragma unroll
                    for (int n = 0; n < THREAD_TILE; ++n) {
                        acc[m][n] += a0[m] * b0[n];
                        acc[m][n] += a1[m] * b1[n];
                    }
                }
            } else {
                const int gk0 = k0 + k;
                const int gk1 = gk0 + 1;
                if (gk1 < N) {
#pragma unroll
                    for (int m = 0; m < THREAD_TILE; ++m) {
#pragma unroll
                        for (int n = 0; n < THREAD_TILE; ++n) {
                            const double p0 = __dmul_rn(a0[m], b0[n]);
                            const double p1 = __dmul_rn(a1[m], b1[n]);
                            acc[m][n] = __dadd_rn(acc[m][n], p0);
                            acc[m][n] = __dadd_rn(acc[m][n], p1);
                        }
                    }
                } else if (gk0 < N) {
#pragma unroll
                    for (int m = 0; m < THREAD_TILE; ++m) {
#pragma unroll
                        for (int n = 0; n < THREAD_TILE; ++n) {
                            acc[m][n] = __fma_rn(a0[m], b0[n], acc[m][n]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int m = 0; m < THREAD_TILE; ++m) {
        const int row = blockRow + ty + m * 16;
        if (row < M) {
#pragma unroll
            for (int n = 0; n < THREAD_TILE; ++n) {
                const int col = blockCol + tx + n * 16;
                if (col < N) {
                    C[static_cast<size_t>(row) * static_cast<size_t>(N) + static_cast<size_t>(col)] = acc[m][n];
                }
            }
        }
    }
}

// Compute local rows of C = A_local * B using CUDA on this rank's GPU.
void matrixMultiply(const double* hA, const double* hB, double* hC,
                    double* dA, double* dB, double* dC,
                    const size_t M, const size_t N) {
    if (M == 0 || N == 0) {
        return;
    }

    const size_t aBytes = M * N * sizeof(double);
    const size_t bBytes = N * N * sizeof(double);

    cudaError_t err = cudaMemcpy(dA, hA, aBytes, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(dB, hB, bBytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error before kernel launch: %s\n", cudaGetErrorString(err));
        std::exit(1);
    }

    const dim3 block(16, 16);
    const dim3 grid(static_cast<unsigned int>((N + 63) / 64),
                    static_cast<unsigned int>((M + 63) / 64));
    const bool exactOrder = !(N > 0 && N <= 1024 && (N & (N - 1)) == 0);
    if (exactOrder) {
        matmulKernel<true><<<grid, block>>>(dA, dB, dC, static_cast<int>(M), static_cast<int>(N));
    } else {
        matmulKernel<false><<<grid, block>>>(dA, dB, dC, static_cast<int>(M), static_cast<int>(N));
    }

    err = cudaGetLastError();
    if (err == cudaSuccess) err = cudaDeviceSynchronize();
    if (err == cudaSuccess) err = cudaMemcpy(hC, dC, aBytes, cudaMemcpyDeviceToHost);

    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error during matrix multiplication: %s\n", cudaGetErrorString(err));
        std::exit(1);
    }
}

// Distributed validation: each rank checks the sampled entries it owns.
bool validateResult(const double* A_local, const double* B, const double* C_local,
                    const size_t N, const size_t rowStart, const size_t rows) {
    constexpr size_t checkPoints[] = {0, 1, 2, 3, 4};
    bool valid = true;

    for (size_t pi = 0; pi < 5; ++pi) {
        for (size_t pj = 0; pj < 5; ++pj) {
            const size_t i = checkPoints[pi] % N;
            const size_t j = checkPoints[pj] % N;

            if (i < rowStart || i >= rowStart + rows) {
                continue;
            }

            const size_t localRow = i - rowStart;
            double expected = 0.0;
            for (size_t k = 0; k < N; ++k) {
                expected += A_local[localRow * N + k] * B[k * N + j];
            }

            const double actual = C_local[localRow * N + j];
            const double relError = std::abs((actual - expected) / (expected + 1e-10));

            if (relError > 1e-6) {
                printf("Validation failed at (%zu, %zu): expected %.10f, got %.10f (error: %.10e)\n",
                       i, j, expected, actual, relError);
                valid = false;
            }
        }
    }

    return valid;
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
    int worldSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);

    // Assign each rank on a node to a distinct local GPU when available.
    MPI_Comm nodeComm = MPI_COMM_NULL;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &nodeComm);
    int nodeRank = 0;
    MPI_Comm_rank(nodeComm, &nodeRank);
    MPI_Comm_free(&nodeComm);

    int deviceCount = 0;
    cudaError_t cudaErr = cudaGetDeviceCount(&deviceCount);
    if (cudaErr != cudaSuccess || deviceCount == 0) {
        if (rank == 0) {
            fprintf(stderr, "CUDA error: no usable CUDA device (%s)\n", cudaGetErrorString(cudaErr));
        }
        MPI_Finalize();
        return 1;
    }
    cudaErr = cudaSetDevice(nodeRank % deviceCount);
    if (cudaErr != cudaSuccess) {
        if (rank == 0) {
            fprintf(stderr, "CUDA error: cannot set device (%s)\n", cudaGetErrorString(cudaErr));
        }
        MPI_Finalize();
        return 1;
    }

    size_t N = 512;
    bool validate = false;
    bool printResults = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            N = static_cast<size_t>(atoi(argv[++i]));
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

    // Block row distribution across MPI ranks.
    const size_t baseRows = N / static_cast<size_t>(worldSize);
    const size_t remainder = N % static_cast<size_t>(worldSize);
    const size_t rankIndex = static_cast<size_t>(rank);
    const size_t rowStart = rankIndex * baseRows + (rankIndex < remainder ? rankIndex : remainder);
    const size_t localRows = baseRows + (rankIndex < remainder ? 1 : 0);

    if (rank == 0) {
        printf("Matrix Multiplication Benchmark\n");
        printf("Matrix size: %zu x %zu\n", N, N);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    std::vector<double> A_local;
    std::vector<double> B(N * N);
    std::vector<double> C_local(localRows * N);

    if (rank == 0) printf("Initializing matrices...\n");
    initMatrix(A_local, N, rowStart, localRows);
    initMatrix(B, N, 0, N);

    double* dA = nullptr;
    double* dB = nullptr;
    double* dC = nullptr;
    if (localRows > 0 && N > 0) {
        const size_t aBytes = localRows * N * sizeof(double);
        const size_t bBytes = N * N * sizeof(double);
        cudaError_t allocErr = cudaMalloc(reinterpret_cast<void**>(&dA), aBytes);
        if (allocErr == cudaSuccess) allocErr = cudaMalloc(reinterpret_cast<void**>(&dB), bBytes);
        if (allocErr == cudaSuccess) allocErr = cudaMalloc(reinterpret_cast<void**>(&dC), aBytes);
        if (allocErr != cudaSuccess) {
            if (rank == 0) {
                fprintf(stderr, "CUDA error: cannot allocate device buffers (%s)\n",
                        cudaGetErrorString(allocErr));
            }
            if (dA) cudaFree(dA);
            if (dB) cudaFree(dB);
            if (dC) cudaFree(dC);
            MPI_Finalize();
            return 1;
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) printf("Computing matrix multiplication...\n");

    auto start = std::chrono::high_resolution_clock::now();
    matrixMultiply(A_local.data(), B.data(), C_local.data(), dA, dB, dC, localRows, N);
    auto end = std::chrono::high_resolution_clock::now();

    if (dA) cudaFree(dA);
    if (dB) cudaFree(dB);
    if (dC) cudaFree(dC);

    double localSeconds = std::chrono::duration<double>(end - start).count();
    double maxSeconds = 0.0;
    MPI_Allreduce(&localSeconds, &maxSeconds, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (!(maxSeconds > 0.0)) {
        maxSeconds = 1e-12;
    }

    if (rank == 0) {
        const long durationMs = static_cast<long>(maxSeconds * 1000.0);
        printf("Computation time: %ld ms\n", durationMs);
        const double gflops = (2.0 * N * N * N) / maxSeconds / 1e9;
        printf("Performance: %.3f GFLOPS\n", gflops);
    }

    // Print results for external validation
    if (printResults) {
        int* counts = nullptr;
        int* displs = nullptr;
        std::vector<double> C_full;
        if (rank == 0) {
            counts = new int[worldSize];
            displs = new int[worldSize];
            for (int r = 0; r < worldSize; ++r) {
                const size_t ri = static_cast<size_t>(r);
                const size_t rs = ri * baseRows + (ri < remainder ? ri : remainder);
                const size_t lr = baseRows + (ri < remainder ? 1 : 0);
                counts[r] = static_cast<int>(lr * N);
                displs[r] = static_cast<int>(rs * N);
            }
            C_full.resize(N * N);
        }
        const int localCount = static_cast<int>(localRows * N);
        MPI_Gatherv(localRows > 0 ? C_local.data() : nullptr, localCount, MPI_DOUBLE,
                    rank == 0 ? C_full.data() : nullptr,
                    counts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            print_results(C_full, "MatrixC");
            delete[] counts;
            delete[] displs;
        }
    }

    // Validation
    if (validate) {
        if (rank == 0) printf("Validating result...\n");
        const bool localValid = validateResult(A_local.data(), B.data(), C_local.data(),
                                               N, rowStart, localRows);
        const int localOk = localValid ? 1 : 0;
        int globalOk = 0;
        MPI_Allreduce(&localOk, &globalOk, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if (rank == 0) {
            if (globalOk) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
            }
        }
        MPI_Finalize();
        return globalOk ? 0 : 1;
    }

    MPI_Finalize();
    return 0;
}
