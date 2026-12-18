#include <mpi.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../common/results_output.hpp"

// Generate pseudo-random values for matrix initialization
constexpr double getPseudoRndValue(const size_t N, const size_t i, const size_t j) noexcept {
    return (((i + 1) * (i + j + 1) * 1299709) % (N * N)) / static_cast<double>(N * N);
}

void initMatrix(std::vector<double>& mat, const size_t N) {
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            mat[i * N + j] = getPseudoRndValue(N, i, j);
        }
    }
}

void initMatrixRows(std::vector<double>& mat, const size_t N, const size_t rowStart, const size_t numRows) {
    for (size_t li = 0; li < numRows; ++li) {
        const size_t i = rowStart + li;
        for (size_t j = 0; j < N; ++j) {
            mat[li * N + j] = getPseudoRndValue(N, i, j);
        }
    }
}

void matrixMultiply(const std::vector<double>& A, const std::vector<double>& B,
                    std::vector<double>& C, const size_t N, const size_t numRows) {
    for (size_t i = 0; i < numRows; ++i) {
        double* __restrict__ crow = C.data() + i * N;
        const double* __restrict__ arow = A.data() + i * N;
        for (size_t j = 0; j < N; ++j) {
            crow[j] = 0.0;
        }
        for (size_t k = 0; k < N; ++k) {
            const double aik = arow[k];
            const double* __restrict__ brow = B.data() + k * N;
            for (size_t j = 0; j < N; ++j) {
                crow[j] += aik * brow[j];
            }
        }
    }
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

    size_t N = 512;
    bool validate = false;
    bool printResults = false;
    int exitCode = 0;
    
    // Parse command line arguments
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

    // Row-block decomposition of A and C across ranks
    const size_t rowStart = (N * static_cast<size_t>(rank)) / static_cast<size_t>(size);
    const size_t rowEnd = (N * static_cast<size_t>(rank + 1)) / static_cast<size_t>(size);
    const size_t numRows = rowEnd - rowStart;

    if (rank == 0) {
        printf("Matrix Multiplication Benchmark\n");
        printf("Matrix size: %zu x %zu\n", N, N);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }
    
    // Allocate local row blocks of A and C, and a full copy of B on every rank
    std::vector<double> A(numRows * N);
    std::vector<double> B(N * N);
    std::vector<double> C(numRows * N);
    
    // Initialize matrices (deterministic, so identical on all ranks without communication)
    if (rank == 0) {
        printf("Initializing matrices...\n");
    }
    initMatrixRows(A, N, rowStart, numRows);
    initMatrix(B, N);
    
    // Perform matrix multiplication
    if (rank == 0) {
        printf("Computing matrix multiplication...\n");
    }
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    
    matrixMultiply(A, B, C, N, numRows);
    
    MPI_Barrier(MPI_COMM_WORLD);
    const double localElapsed = MPI_Wtime() - start;
    double elapsed = 0.0;
    MPI_Reduce(&localElapsed, &elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    
    // Gather C to rank 0 when needed for printing and/or validation
    std::vector<double> Cfull;
    if (printResults || validate) {
        std::vector<int> counts;
        std::vector<int> displs;
        if (rank == 0) {
            counts.resize(static_cast<size_t>(size));
            displs.resize(static_cast<size_t>(size));
            for (int r = 0; r < size; ++r) {
                const size_t rs = (N * static_cast<size_t>(r)) / static_cast<size_t>(size);
                const size_t re = (N * static_cast<size_t>(r + 1)) / static_cast<size_t>(size);
                counts[static_cast<size_t>(r)] = static_cast<int>((re - rs) * N);
                displs[static_cast<size_t>(r)] = static_cast<int>(rs * N);
            }
            Cfull.resize(N * N);
        }
        const int localCount = static_cast<int>(numRows * N);
        MPI_Gatherv(C.data(), localCount, MPI_DOUBLE,
                    rank == 0 ? Cfull.data() : nullptr,
                    rank == 0 ? counts.data() : nullptr,
                    rank == 0 ? displs.data() : nullptr,
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }

    if (rank == 0) {
        const long long durationMs = static_cast<long long>(elapsed * 1000.0);
        printf("Computation time: %lld ms\n", durationMs);
        
        // Calculate GFLOPS
        const double seconds = elapsed > 0.0 ? elapsed : (durationMs / 1000.0);
        const double gflops = (2.0 * N * N * N) / seconds / 1e9;
        printf("Performance: %.3f GFLOPS\n", gflops);
        
        // Print results for external validation
        if (printResults) {
            print_results(Cfull, "MatrixC");
        }
        
        // Validation
        if (validate) {
            printf("Validating result...\n");
            std::vector<double> Afull(N * N);
            initMatrix(Afull, N);
            bool valid = validateResult(Afull, B, Cfull, N);
            
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
                exitCode = 1;
            }
        }
    }

    MPI_Bcast(&exitCode, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return exitCode;
}
