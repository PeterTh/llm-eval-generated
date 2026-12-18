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

// Tiled double-precision SGEMM: C[M x N] = A[M x K] * B[K x N]
// Block tile: BM x BN with BK inner tile; 16x16 threads, 4x4 register blocking.
namespace {
constexpr int BM = 64;
constexpr int BN = 64;
constexpr int BK = 16;
constexpr int THREAD_DIM = 16;
constexpr int REG = 4;

__global__ void matmulKernel(const double* __restrict__ A,
                             const double* __restrict__ B,
                             double* __restrict__ C,
                             const size_t M, const size_t N, const size_t K) {
    __shared__ double As[BM][BK + 1];
    __shared__ double Bs[BK][BN + 1];

    const size_t blockRow = static_cast<size_t>(blockIdx.y) * BM;
    const size_t blockCol = static_cast<size_t>(blockIdx.x) * BN;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * THREAD_DIM + tx;

    double sum[REG][REG];
    #pragma unroll
    for (int r = 0; r < REG; ++r)
        #pragma unroll
        for (int c = 0; c < REG; ++c)
            sum[r][c] = 0.0;

    for (size_t bk = 0; bk < K; bk += BK) {
        // Load A tile [BM x BK]
        for (int idx = tid; idx < BM * BK; idx += THREAD_DIM * THREAD_DIM) {
            const int row = idx / BK;
            const int col = idx % BK;
            const size_t gr = blockRow + row;
            const size_t gc = bk + col;
            As[row][col] = (gr < M && gc < K) ? A[gr * K + gc] : 0.0;
        }
        // Load B tile [BK x BN]
        for (int idx = tid; idx < BK * BN; idx += THREAD_DIM * THREAD_DIM) {
            const int row = idx / BN;
            const int col = idx % BN;
            const size_t gr = bk + row;
            const size_t gc = blockCol + col;
            Bs[row][col] = (gr < K && gc < N) ? B[gr * N + gc] : 0.0;
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            double a[REG];
            double b[REG];
            #pragma unroll
            for (int r = 0; r < REG; ++r)
                a[r] = As[ty + r * THREAD_DIM][k];
            #pragma unroll
            for (int c = 0; c < REG; ++c)
                b[c] = Bs[k][tx + c * THREAD_DIM];
            #pragma unroll
            for (int r = 0; r < REG; ++r)
                #pragma unroll
                for (int c = 0; c < REG; ++c)
                    sum[r][c] += a[r] * b[c];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < REG; ++r) {
        const size_t gr = blockRow + ty + r * THREAD_DIM;
        if (gr >= M) continue;
        #pragma unroll
        for (int c = 0; c < REG; ++c) {
            const size_t gc = blockCol + tx + c * THREAD_DIM;
            if (gc < N) {
                C[gr * N + gc] = sum[r][c];
            }
        }
    }
}
} // namespace

struct DeviceBuffer {
    double* ptr = nullptr;
    size_t bytes = 0;
    ~DeviceBuffer() { if (ptr) cudaFree(ptr); }
    void alloc(size_t b) {
        if (ptr) { cudaFree(ptr); ptr = nullptr; }
        bytes = b;
        if (b > 0) {
            cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&ptr), b);
            if (err != cudaSuccess) {
                fprintf(stderr, "CUDA malloc failed: %s\n", cudaGetErrorString(err));
                std::exit(1);
            }
        }
    }
};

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
    int mpiProvided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &mpiProvided);

    int rank = 0, worldSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);

    size_t N = 512;
    bool validate = false;
    bool printResults = false;
    bool badArgs = false;
    
    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            long long v = atoll(argv[++i]);
            if (v <= 0) { badArgs = true; } else { N = static_cast<size_t>(v); }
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
            badArgs = true;
        }
    }
    if (badArgs) {
        MPI_Finalize();
        return 1;
    }

    // Assign GPUs to MPI ranks: one rank per GPU on each node where possible.
    int localRank = 0, localSize = 1;
    MPI_Comm nodeComm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &nodeComm);
    MPI_Comm_rank(nodeComm, &localRank);
    MPI_Comm_size(nodeComm, &localSize);

    int deviceCount = 0;
    cudaError_t cerr = cudaGetDeviceCount(&deviceCount);
    if (cerr != cudaSuccess || deviceCount < 1) {
        if (rank == 0) {
            fprintf(stderr, "CUDA device unavailable: %s\n", cudaGetErrorString(cerr));
        }
        MPI_Comm_free(&nodeComm);
        MPI_Finalize();
        return 1;
    }
    int device = localRank % deviceCount;
    cudaSetDevice(device);

    if (rank == 0) {
        printf("Matrix Multiplication Benchmark\n");
        printf("Matrix size: %zu x %zu\n", N, N);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Partition rows of A/C across MPI ranks
    const size_t baseRows = N / static_cast<size_t>(worldSize);
    const size_t remRows = N % static_cast<size_t>(worldSize);
    const size_t localRows = baseRows + (static_cast<size_t>(rank) < remRows ? 1 : 0);
    const size_t rowOffset = static_cast<size_t>(rank) * baseRows +
                             (static_cast<size_t>(rank) < remRows ? static_cast<size_t>(rank) : remRows);

    // Allocate matrices. Each rank deterministically initializes full A and B,
    // then works on its own contiguous block of C rows.
    std::vector<double> A(N * N);
    std::vector<double> B(N * N);
    std::vector<double> Clocal(localRows * N);
    std::vector<double> C;

    if (rank == 0) printf("Initializing matrices...\n");
    initMatrix(A, N);
    initMatrix(B, N);

    if (rank == 0) printf("Computing matrix multiplication...\n");

    DeviceBuffer dA, dB, dC;
    const size_t rowElems = localRows * N;
    dA.alloc((rowElems > 0 ? rowElems : 1) * sizeof(double));
    dB.alloc(N * N * sizeof(double));
    dC.alloc((rowElems > 0 ? rowElems : 1) * sizeof(double));

    if (rowElems > 0) {
        if (cudaMemcpy(dA.ptr, A.data() + rowOffset * N,
                       rowElems * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(dB.ptr, B.data(), N * N * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) {
            if (rank == 0) fprintf(stderr, "CUDA host-to-device copy failed\n");
            MPI_Comm_free(&nodeComm);
            MPI_Finalize();
            return 1;
        }
    }

    // Grid dimensions for the tiled kernel
    dim3 block(THREAD_DIM, THREAD_DIM);
    dim3 grid(static_cast<unsigned int>((N + BN - 1) / BN),
              static_cast<unsigned int>((localRows + BM - 1) / BM));

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    if (rowElems > 0) {
        matmulKernel<<<grid, block>>>(dA.ptr, dB.ptr, dC.ptr, localRows, N, N);
        cudaError_t kerr = cudaDeviceSynchronize();
        if (kerr != cudaSuccess) {
            if (rank == 0) fprintf(stderr, "CUDA kernel failed: %s\n", cudaGetErrorString(kerr));
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
    double elapsed = MPI_Wtime() - start;
    double maxElapsed = 0.0;
    MPI_Reduce(&elapsed, &maxElapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rowElems > 0) {
        cudaError_t cerr2 = cudaMemcpy(Clocal.data(), dC.ptr,
                                       rowElems * sizeof(double), cudaMemcpyDeviceToHost);
        if (cerr2 != cudaSuccess) {
            if (rank == 0) fprintf(stderr, "CUDA device-to-host copy failed: %s\n",
                                   cudaGetErrorString(cerr2));
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    // Gather result rows onto rank 0 for printing / validation
    std::vector<int> recvCounts, displs;
    if (rank == 0) {
        C.resize(N * N);
        recvCounts.resize(worldSize);
        displs.resize(worldSize);
        int disp = 0;
        for (int r = 0; r < worldSize; ++r) {
            const size_t rows = baseRows + (static_cast<size_t>(r) < remRows ? 1 : 0);
            const int cnt = static_cast<int>(rows * N);
            recvCounts[r] = cnt;
            displs[r] = disp;
            disp += cnt;
        }
    }
    const int sendCount = static_cast<int>(rowElems);
    MPI_Gatherv(Clocal.data(), sendCount, MPI_DOUBLE,
                (rank == 0 ? C.data() : nullptr), recvCounts.data(), displs.data(),
                MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        auto duration = static_cast<long>(maxElapsed * 1000.0);
        printf("Computation time: %ld ms\n", duration);
        const double seconds = maxElapsed > 0.0 ? maxElapsed : 1e-9;
        double gflops = (2.0 * static_cast<double>(N) * static_cast<double>(N) *
                         static_cast<double>(N)) / seconds / 1e9;
        printf("Performance: %.3f GFLOPS\n", gflops);

        if (printResults) {
            print_results(C, "MatrixC");
        }

        int ret = 0;
        if (validate) {
            printf("Validating result...\n");
            bool valid = validateResult(A, B, C, N);
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
                ret = 1;
            }
        }
        MPI_Comm_free(&nodeComm);
        MPI_Finalize();
        return ret;
    }

    MPI_Comm_free(&nodeComm);
    MPI_Finalize();
    return 0;
}
