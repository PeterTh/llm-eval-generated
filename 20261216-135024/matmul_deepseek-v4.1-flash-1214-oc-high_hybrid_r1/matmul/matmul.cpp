#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>

#include "../common/results_output.hpp"

#include <climits>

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

__global__ void matmulKernel(const double* __restrict__ A,
                             const double* __restrict__ B,
                             double* __restrict__ C,
                             const size_t N,
                             const size_t rowStart,
                             const size_t numRows) {
    constexpr unsigned int TILE = 32;
    __shared__ double As[TILE][TILE];
    __shared__ double Bs[TILE][TILE];

    const unsigned int tx = threadIdx.x;
    const unsigned int ty = threadIdx.y;
    const size_t localRow = static_cast<size_t>(blockIdx.y) * TILE + ty;
    const size_t col = static_cast<size_t>(blockIdx.x) * TILE + tx;
    const bool rowActive = localRow < numRows;
    const size_t globalRow = rowStart + localRow;

    double sum = 0.0;
    for (size_t kt = 0; kt < N; kt += TILE) {
        const size_t kRow = kt + ty;
        const size_t kCol = kt + tx;

        if (col < N && kRow < N) {
            Bs[ty][tx] = B[kRow * N + col];
        } else {
            Bs[ty][tx] = 0.0;
        }
        if (rowActive && kCol < N) {
            As[ty][tx] = A[globalRow * N + kCol];
        } else {
            As[ty][tx] = 0.0;
        }
        __syncthreads();

        #pragma unroll
        for (unsigned int kk = 0; kk < TILE; ++kk) {
            sum += As[ty][kk] * Bs[kk][tx];
        }
        __syncthreads();
    }

    if (rowActive && col < N) {
        C[localRow * N + col] = sum;
    }
}

struct DeviceConfig {
    int device;
    size_t rowStart;
    size_t numRows;
};

static void computeOnDevice(const DeviceConfig& cfg,
                            const std::vector<double>& A,
                            const std::vector<double>& B,
                            std::vector<double>& C,
                            const size_t localRowOffset,
                            const size_t N) {
    if (cfg.numRows == 0) {
        return;
    }

    cudaError_t err = cudaSetDevice(cfg.device);
    if (err != cudaSuccess) {
        fprintf(stderr, "cudaSetDevice failed: %s\n", cudaGetErrorString(err));
        return;
    }

    const size_t matElems = N * N;
    double* dA = nullptr;
    double* dB = nullptr;
    double* dC = nullptr;

    err = cudaMalloc(reinterpret_cast<void**>(&dA), matElems * sizeof(double));
    if (err == cudaSuccess) {
        err = cudaMalloc(reinterpret_cast<void**>(&dB), matElems * sizeof(double));
    }
    if (err == cudaSuccess) {
        err = cudaMalloc(reinterpret_cast<void**>(&dC), cfg.numRows * N * sizeof(double));
    }

    if (err == cudaSuccess) {
        err = cudaMemcpy(dA, A.data(), matElems * sizeof(double), cudaMemcpyHostToDevice);
    }
    if (err == cudaSuccess) {
        err = cudaMemcpy(dB, B.data(), matElems * sizeof(double), cudaMemcpyHostToDevice);
    }

    if (err == cudaSuccess) {
        constexpr unsigned int TILE = 32;
        const dim3 block(TILE, TILE);
        const dim3 grid(static_cast<unsigned int>((N + TILE - 1) / TILE),
                        static_cast<unsigned int>((cfg.numRows + TILE - 1) / TILE));
        matmulKernel<<<grid, block>>>(dA, dB, dC, N, cfg.rowStart, cfg.numRows);
        err = cudaGetLastError();
        if (err == cudaSuccess) {
            err = cudaDeviceSynchronize();
        }
    }

    if (err == cudaSuccess) {
        err = cudaMemcpy(C.data() + localRowOffset * N, dC,
                         cfg.numRows * N * sizeof(double), cudaMemcpyDeviceToHost);
    }

    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error on device %d: %s\n", cfg.device, cudaGetErrorString(err));
    }

    cudaFree(dC);
    cudaFree(dB);
    cudaFree(dA);
}

void matrixMultiply(const std::vector<double>& A, const std::vector<double>& B,
                    std::vector<double>& C, const size_t N,
                    const std::vector<DeviceConfig>& configs,
                    const size_t localRowStart) {
    const int ndev = static_cast<int>(configs.size());
    const size_t rowBase = configs.empty() ? 0 : configs[0].rowStart;

    #pragma omp parallel for schedule(static) num_threads(ndev > 0 ? ndev : 1)
    for (int d = 0; d < ndev; ++d) {
        computeOnDevice(configs[d], A, B, C, configs[d].rowStart - rowBase, N);
    }
    (void)localRowStart;
}

bool validateResult(const std::vector<double>& A, const std::vector<double>& B,
                    const std::vector<double>& C, const size_t N) {
    constexpr size_t checkPoints[] = {0, 1, 2, 3, 4};
    int allValid = 1;

    #pragma omp parallel for collapse(2) schedule(static) reduction(&:allValid)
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
                allValid = 0;
            }
        }
    }

    return allValid != 0;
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
    int mpiProvided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &mpiProvided);

    int rank = 0;
    int commSize = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &commSize);

    size_t N = 512;
    bool validate = false;
    bool printResults = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            N = atoi(argv[++i]);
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

    if (N == 0) {
        if (rank == 0) {
            printf("Matrix Multiplication Benchmark\n");
            printf("Matrix size: %zu x %zu\n", N, N);
            printf("Validation: %s\n", validate ? "enabled" : "disabled");
            if (printResults) {
                std::vector<double> empty;
                print_results(empty, "MatrixC");
            }
            if (validate) {
                printf("Validating result...\n");
                printf("Validation: PASSED\n");
            }
        }
        MPI_Finalize();
        return 0;
    }

    if (rank == 0) {
        printf("Matrix Multiplication Benchmark\n");
        printf("Matrix size: %zu x %zu\n", N, N);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    const size_t baseRows = N / static_cast<size_t>(commSize);
    const size_t remRows = N % static_cast<size_t>(commSize);
    const size_t localRowStart = static_cast<size_t>(rank) * baseRows +
                                 std::min(static_cast<size_t>(rank), remRows);
    const size_t localRows = baseRows + (static_cast<size_t>(rank) < remRows ? 1 : 0);

    std::vector<double> A(N * N);
    std::vector<double> B(N * N);
    std::vector<double> localC(localRows * N);

    if (rank == 0) {
        printf("Initializing matrices...\n");
    }
    initMatrix(A, N);
    initMatrix(B, N);

    int localRanks = 1;
    int localRank = 0;
    MPI_Comm sharedComm = MPI_COMM_NULL;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &sharedComm);
    if (sharedComm != MPI_COMM_NULL) {
        MPI_Comm_rank(sharedComm, &localRank);
        MPI_Comm_size(sharedComm, &localRanks);
    }

    int deviceCount = 0;
    cudaGetDeviceCount(&deviceCount);
    if (deviceCount < 1) {
        deviceCount = 1;
    }

    std::vector<int> rankDevices;
    if (localRanks >= deviceCount) {
        rankDevices.push_back(localRank % deviceCount);
    } else {
        const int baseDev = deviceCount / localRanks;
        const int remDev = deviceCount % localRanks;
        const int count = baseDev + (localRank < remDev ? 1 : 0);
        const int start = localRank * baseDev + std::min(localRank, remDev);
        for (int d = 0; d < count; ++d) {
            rankDevices.push_back((start + d) % deviceCount);
        }
    }

    std::vector<DeviceConfig> configs;
    const int ndev = static_cast<int>(rankDevices.size());
    const size_t devBase = localRows / static_cast<size_t>(ndev);
    const size_t devRem = localRows % static_cast<size_t>(ndev);
    size_t offset = 0;
    for (int d = 0; d < ndev; ++d) {
        const size_t rows = devBase + (static_cast<size_t>(d) < devRem ? 1 : 0);
        configs.push_back({rankDevices[d], localRowStart + offset, rows});
        offset += rows;
    }

    for (int d : rankDevices) {
        cudaSetDevice(d);
        cudaFree(nullptr);
    }

    if (rank == 0) {
        printf("Computing matrix multiplication...\n");
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    matrixMultiply(A, B, localC, N, configs, localRowStart);

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    long localDurationMs = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    long durationMs = 0;
    MPI_Reduce(&localDurationMs, &durationMs, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    std::vector<double> C;
    if (rank == 0) {
        C.resize(N * N);
    }

    const bool needGather = validate || printResults;
    if (needGather) {
        std::vector<int> recvCounts(commSize, 0);
        std::vector<int> displs(commSize, 0);
        for (int r = 0; r < commSize; ++r) {
            const size_t rows = baseRows + (static_cast<size_t>(r) < remRows ? 1 : 0);
            const size_t startRow = static_cast<size_t>(r) * baseRows +
                                    std::min(static_cast<size_t>(r), remRows);
            recvCounts[r] = static_cast<int>(rows * N);
            displs[r] = static_cast<int>(startRow * N);
        }
        const int sendCount = static_cast<int>(localRows * N);
        MPI_Gatherv(localC.data(), sendCount, MPI_DOUBLE,
                    rank == 0 ? C.data() : nullptr,
                    recvCounts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }

    if (rank == 0) {
        printf("Computation time: %ld ms\n", durationMs);

        double gflops = (2.0 * N * N * N) / (durationMs / 1000.0) / 1e9;
        printf("Performance: %.3f GFLOPS\n", gflops);

        if (printResults) {
            print_results(C, "MatrixC");
        }
    }

    int exitCode = 0;
    if (validate) {
        int validLocal = 0;
        if (rank == 0) {
            printf("Validating result...\n");
            validLocal = validateResult(A, B, C, N) ? 1 : 0;
            if (validLocal) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
            }
        }
        int validGlobal = 0;
        MPI_Bcast(&validLocal, 1, MPI_INT, 0, MPI_COMM_WORLD);
        validGlobal = validLocal;
        exitCode = validGlobal ? 0 : 1;
    }

    if (sharedComm != MPI_COMM_NULL) {
        MPI_Comm_free(&sharedComm);
    }
    MPI_Finalize();
    return exitCode;
}
