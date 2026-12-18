#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>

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

void matrixMultiplyLocal(const double* __restrict Aloc,
                         const double* __restrict B,
                         double* __restrict Cloc,
                         const size_t localRows, const size_t N) {
    constexpr size_t IB = 64;
    constexpr size_t JB = 64;
    std::vector<double> tile(IB * JB);

    for (size_t ib = 0; ib < localRows; ib += IB) {
        const size_t iEnd = std::min(ib + IB, localRows);
        const size_t iCount = iEnd - ib;
        for (size_t jb = 0; jb < N; jb += JB) {
            const size_t jEnd = std::min(jb + JB, N);
            const size_t jCount = jEnd - jb;

            std::fill(tile.begin(), tile.begin() + iCount * JB, 0.0);

            for (size_t k = 0; k < N; ++k) {
                const double* __restrict brow = B + k * N + jb;
                for (size_t i = 0; i < iCount; ++i) {
                    const double a = Aloc[(ib + i) * N + k];
                    double* __restrict trow = tile.data() + i * JB;
                    for (size_t j = 0; j < jCount; ++j) {
                        trow[j] += a * brow[j];
                    }
                }
            }

            for (size_t i = 0; i < iCount; ++i) {
                double* __restrict crow = Cloc + (ib + i) * N + jb;
                const double* __restrict trow = tile.data() + i * JB;
                for (size_t j = 0; j < jCount; ++j) {
                    crow[j] = trow[j];
                }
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

    if (rank == 0) {
        printf("Matrix Multiplication Benchmark\n");
        printf("Matrix size: %zu x %zu\n", N, N);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }
    
    // Row partition across MPI ranks
    const size_t base = N / static_cast<size_t>(size);
    const size_t rem = N % static_cast<size_t>(size);
    const size_t localRows = base + (static_cast<size_t>(rank) < rem ? 1 : 0);
    const size_t localElems = localRows * N;

    std::vector<int> counts(size), displs(size);
    for (int r = 0; r < size; ++r) {
        const size_t rRows = base + (static_cast<size_t>(r) < rem ? 1 : 0);
        const size_t rOff = static_cast<size_t>(r) * base +
                            std::min(static_cast<size_t>(r), rem);
        counts[r] = static_cast<int>(rRows * N);
        displs[r] = static_cast<int>(rOff * N);
    }

    std::vector<double> A, B, C;
    std::vector<double> Aloc(localElems);
    std::vector<double> Bloc(N * N);
    std::vector<double> Cloc(localElems, 0.0);

    if (rank == 0) {
        A.resize(N * N);
        B.resize(N * N);
        C.resize(N * N);
        printf("Initializing matrices...\n");
        initMatrix(A, N);
        initMatrix(B, N);
        Bloc = B;
    }

    MPI_Scatterv(rank == 0 ? A.data() : nullptr, counts.data(), displs.data(), MPI_DOUBLE,
                 Aloc.data(), static_cast<int>(localElems), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(Bloc.data(), static_cast<int>(N * N), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) printf("Computing matrix multiplication...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();
    
    matrixMultiplyLocal(Aloc.data(), Bloc.data(), Cloc.data(), localRows, N);

    MPI_Gatherv(Cloc.data(), static_cast<int>(localElems), MPI_DOUBLE,
                rank == 0 ? C.data() : nullptr, counts.data(), displs.data(), MPI_DOUBLE,
                0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();

    const long localDuration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    long duration = 0;
    MPI_Reduce(&localDuration, &duration, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Computation time: %ld ms\n", duration);
        
        // Calculate GFLOPS
        double gflops = (2.0 * N * N * N) / (duration / 1000.0) / 1e9;
        printf("Performance: %.3f GFLOPS\n", gflops);
        
        // Print results for external validation
        if (printResults) {
            print_results(C, "MatrixC");
        }
        
        // Validation
        if (validate) {
            printf("Validating result...\n");
            bool valid = validateResult(A, B, C, N);
            
            if (valid) {
                printf("Validation: PASSED\n");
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
