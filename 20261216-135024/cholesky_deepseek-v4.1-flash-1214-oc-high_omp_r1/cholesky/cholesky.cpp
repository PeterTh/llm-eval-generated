#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <omp.h>

#include "../common/results_output.hpp"

// Decomposes positive definite matrix A into L * L^T where L is lower triangular

namespace {

constexpr long long BLOCK = 32;
constexpr long long BS2 = BLOCK * BLOCK;

bool factorDiagonalTile(double* tile, const long long k0) {
    for (long long j = 0; j < BLOCK; ++j) {
        double* row = tile + j * BLOCK;
        double sum = 0.0;
        for (long long t = 0; t < j; ++t) {
            sum += row[t] * row[t];
        }
        const double val = tile[j * BLOCK + j] - sum;
        if (val <= 0.0) {
            printf("Error: Matrix is not positive definite at diagonal element %zu\n",
                   static_cast<size_t>(k0 + j));
            return false;
        }
        const double diag = sqrt(val);
        tile[j * BLOCK + j] = diag;

        long long i = j + 1;
        for (; i + 4 <= BLOCK; i += 4) {
            double* r0 = tile + (i + 0) * BLOCK;
            double* r1 = tile + (i + 1) * BLOCK;
            double* r2 = tile + (i + 2) * BLOCK;
            double* r3 = tile + (i + 3) * BLOCK;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            for (long long t = 0; t < j; ++t) {
                const double d = row[t];
                s0 += r0[t] * d;
                s1 += r1[t] * d;
                s2 += r2[t] * d;
                s3 += r3[t] * d;
            }
            r0[j] = (r0[j] - s0) / diag;
            r1[j] = (r1[j] - s1) / diag;
            r2[j] = (r2[j] - s2) / diag;
            r3[j] = (r3[j] - s3) / diag;
        }
        for (; i < BLOCK; ++i) {
            double* ri = tile + i * BLOCK;
            double s = 0.0;
            for (long long t = 0; t < j; ++t) {
                s += ri[t] * row[t];
            }
            ri[j] = (ri[j] - s) / diag;
        }
    }
    return true;
}

void solvePanelTile(double* panel, const double* diag) {
    for (long long r = 0; r < BLOCK; r += 4) {
        double* r0 = panel + (r + 0) * BLOCK;
        double* r1 = panel + (r + 1) * BLOCK;
        double* r2 = panel + (r + 2) * BLOCK;
        double* r3 = panel + (r + 3) * BLOCK;
        for (long long j = 0; j < BLOCK; ++j) {
            const double* dj = diag + j * BLOCK;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            for (long long t = 0; t < j; ++t) {
                const double d = dj[t];
                s0 += r0[t] * d;
                s1 += r1[t] * d;
                s2 += r2[t] * d;
                s3 += r3[t] * d;
            }
            const double d = dj[j];
            r0[j] = (r0[j] - s0) / d;
            r1[j] = (r1[j] - s1) / d;
            r2[j] = (r2[j] - s2) / d;
            r3[j] = (r3[j] - s3) / d;
        }
    }
}

typedef double v4d __attribute__((vector_size(32)));

inline v4d loadu(const double* p) {
    v4d v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void storeu(double* p, v4d v) {
    std::memcpy(p, &v, sizeof(v));
}

void updateTile(double* __restrict__ c, const double* a, const double* b) {
    alignas(64) double bt[BS2];
    for (long long jj = 0; jj < BLOCK; ++jj) {
        const double* brow = b + jj * BLOCK;
        for (long long t = 0; t < BLOCK; ++t) {
            bt[t * BLOCK + jj] = brow[t];
        }
    }

    for (long long ii = 0; ii < BLOCK; ++ii) {
        const double* arow = a + ii * BLOCK;
        double* crow = c + ii * BLOCK;
        v4d acc0 = loadu(crow + 0);
        v4d acc1 = loadu(crow + 4);
        v4d acc2 = loadu(crow + 8);
        v4d acc3 = loadu(crow + 12);
        v4d acc4 = loadu(crow + 16);
        v4d acc5 = loadu(crow + 20);
        v4d acc6 = loadu(crow + 24);
        v4d acc7 = loadu(crow + 28);
        for (long long t = 0; t < BLOCK; ++t) {
            const double at = arow[t];
            const v4d av = {at, at, at, at};
            const double* btr = bt + t * BLOCK;
            acc0 -= av * loadu(btr + 0);
            acc1 -= av * loadu(btr + 4);
            acc2 -= av * loadu(btr + 8);
            acc3 -= av * loadu(btr + 12);
            acc4 -= av * loadu(btr + 16);
            acc5 -= av * loadu(btr + 20);
            acc6 -= av * loadu(btr + 24);
            acc7 -= av * loadu(btr + 28);
        }
        storeu(crow + 0, acc0);
        storeu(crow + 4, acc1);
        storeu(crow + 8, acc2);
        storeu(crow + 12, acc3);
        storeu(crow + 16, acc4);
        storeu(crow + 20, acc5);
        storeu(crow + 24, acc6);
        storeu(crow + 28, acc7);
    }
}

}

bool choleskyDecomposition(std::vector<double>& A, const size_t n) {
    if (n == 0) {
        return true;
    }

    const long long nl = static_cast<long long>(n);
    const long long tiles = (nl + BLOCK - 1) / BLOCK;
    const size_t tileCount = static_cast<size_t>(tiles) * static_cast<size_t>(tiles);
    const size_t totalBytes = tileCount * BS2 * sizeof(double);
    double* raw = static_cast<double*>(std::aligned_alloc(64, totalBytes));
    if (!raw) {
        return false;
    }
    std::unique_ptr<double[], decltype(&std::free)> storage(raw, std::free);
    double* tiled = storage.get();
    bool ok = true;

    #pragma omp parallel
    {
        #pragma omp for schedule(static) collapse(2)
        for (long long ti = 0; ti < tiles; ++ti) {
            for (long long tj = 0; tj < tiles; ++tj) {
                if (tj > ti) {
                    continue;
                }
                double* tile = tiled + (ti * tiles + tj) * BS2;
                const long long gr0 = ti * BLOCK;
                const long long gc0 = tj * BLOCK;
                if (gr0 + BLOCK <= nl && gc0 + BLOCK <= nl) {
                    for (long long r = 0; r < BLOCK; ++r) {
                        const double* src = A.data() + static_cast<size_t>(gr0 + r) * n + static_cast<size_t>(gc0);
                        std::memcpy(tile + r * BLOCK, src, BLOCK * sizeof(double));
                    }
                } else {
                    for (long long r = 0; r < BLOCK; ++r) {
                        const long long gr = gr0 + r;
                        for (long long c = 0; c < BLOCK; ++c) {
                            const long long gc = gc0 + c;
                            if (gr < nl && gc < nl) {
                                tile[r * BLOCK + c] = A[static_cast<size_t>(gr) * n + static_cast<size_t>(gc)];
                            } else {
                                tile[r * BLOCK + c] = (gr == gc) ? 1.0 : 0.0;
                            }
                        }
                    }
                }
            }
        }

        for (long long k = 0; k < tiles && ok; ++k) {
            const long long k0 = k * BLOCK;
            double* diag = tiled + (k * tiles + k) * BS2;

            #pragma omp single
            {
                if (!factorDiagonalTile(diag, k0)) {
                    ok = false;
                }
            }

            if (!ok) {
                break;
            }

            const long long nt = tiles - (k + 1);
            if (nt <= 0) {
                continue;
            }

            #pragma omp for schedule(static)
            for (long long i = k + 1; i < tiles; ++i) {
                double* panel = tiled + (i * tiles + k) * BS2;
                solvePanelTile(panel, diag);
            }

            const long long total = nt * (nt + 1) / 2;
            #pragma omp for schedule(static)
            for (long long p = 0; p < total; ++p) {
                long long r = static_cast<long long>((std::sqrt(8.0 * static_cast<double>(p) + 1.0) - 1.0) * 0.5);
                while ((r + 1) * (r + 2) / 2 <= p) ++r;
                while (r * (r + 1) / 2 > p) --r;
                const long long i = k + 1 + r;
                const long long j = k + 1 + (p - r * (r + 1) / 2);
                double* ci = tiled + (i * tiles + j) * BS2;
                const double* ai = tiled + (i * tiles + k) * BS2;
                const double* bj = tiled + (j * tiles + k) * BS2;
                updateTile(ci, ai, bj);
            }
        }

        if (ok) {
            #pragma omp for schedule(static) collapse(2)
            for (long long ti = 0; ti < tiles; ++ti) {
                for (long long tj = 0; tj < tiles; ++tj) {
                    if (tj > ti) {
                        continue;
                    }
                    const double* tile = tiled + (ti * tiles + tj) * BS2;
                    const long long gr0 = ti * BLOCK;
                    const long long gc0 = tj * BLOCK;
                    if (ti > tj) {
                        if (gc0 + BLOCK <= nl) {
                            for (long long r = 0; r < BLOCK; ++r) {
                                const long long gr = gr0 + r;
                                if (gr < nl) {
                                    std::memcpy(A.data() + static_cast<size_t>(gr) * n + static_cast<size_t>(gc0),
                                                tile + r * BLOCK, BLOCK * sizeof(double));
                                }
                            }
                        } else {
                            const long long nc = nl - gc0;
                            for (long long r = 0; r < BLOCK; ++r) {
                                const long long gr = gr0 + r;
                                if (gr < nl) {
                                    std::memcpy(A.data() + static_cast<size_t>(gr) * n + static_cast<size_t>(gc0),
                                                tile + r * BLOCK, static_cast<size_t>(nc) * sizeof(double));
                                }
                            }
                        }
                    } else {
                        const long long nrows = std::min(BLOCK, nl - gr0);
                        for (long long r = 0; r < nrows; ++r) {
                            const long long gr = gr0 + r;
                            const long long nc = std::min(r + 1, nl - gc0);
                            if (nc > 0) {
                                std::memcpy(A.data() + static_cast<size_t>(gr) * n + static_cast<size_t>(gc0),
                                            tile + r * BLOCK, static_cast<size_t>(nc) * sizeof(double));
                            }
                        }
                    }
                }
            }

            #pragma omp for schedule(static)
            for (long long i = 0; i < nl; ++i) {
                double* row = A.data() + static_cast<size_t>(i) * n;
                for (long long j = i + 1; j < nl; ++j) {
                    row[j] = 0.0;
                }
            }
        }
    }

    return ok;
}

// Generate a symmetric positive definite matrix
void generatePositiveDefiniteMatrix(std::vector<double>& A, const size_t n) {
    // Method: Create A = B * B^T where B is random
    // This guarantees A is positive semi-definite
    // Then add identity to make it strictly positive definite
    
    std::vector<double> B(n * n);
    unsigned int seed = 42;
    
    // Generate random matrix B
    for (size_t i = 0; i < n * n; ++i) {
        B[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
    }
    
    // Compute A = B * B^T
    const long long nl = static_cast<long long>(n);
    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < nl; ++i) {
        for (long long j = 0; j < nl; ++j) {
            double sum = 0.0;
            const double* bi = B.data() + static_cast<size_t>(i) * n;
            const double* bj = B.data() + static_cast<size_t>(j) * n;
            for (long long k = 0; k < nl; ++k) {
                sum += bi[k] * bj[k];
            }
            A[static_cast<size_t>(i) * n + static_cast<size_t>(j)] = sum;
        }
    }
    
    // Add diagonal dominance to ensure positive definiteness
    for (size_t i = 0; i < n; ++i) {
        A[i * n + i] += n;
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


namespace {

int detectPhysicalCores() {
    std::ifstream in("/proc/cpuinfo");
    if (!in) {
        return 0;
    }
    std::set<std::pair<int, int>> ids;
    std::string line;
    int phys = -1;
    int core = -1;
    bool have = false;
    auto flush = [&]() {
        if (have && phys >= 0 && core >= 0) {
            ids.emplace(phys, core);
        }
        phys = -1;
        core = -1;
        have = false;
    };
    while (std::getline(in, line)) {
        if (line.rfind("processor", 0) == 0) {
            flush();
        } else if (line.rfind("physical id", 0) == 0) {
            const auto pos = line.find(':');
            if (pos != std::string::npos) {
                phys = std::atoi(line.c_str() + pos + 1);
                have = true;
            }
        } else if (line.rfind("core id", 0) == 0) {
            const auto pos = line.find(':');
            if (pos != std::string::npos) {
                core = std::atoi(line.c_str() + pos + 1);
                have = true;
            }
        }
    }
    flush();
    return static_cast<int>(ids.size());
}

void configureThreads() {
    const int maxThreads = omp_get_max_threads();
    int physical = detectPhysicalCores();
    if (physical <= 0) {
        physical = static_cast<int>(std::thread::hardware_concurrency());
    }
    if (physical > 0 && maxThreads > physical) {
        omp_set_num_threads(physical);
    }
}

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
            printUsage(argv[0]);
            return 0;
        } else {
            printf("Unknown option: %s\n", argv[i]);
            printUsage(argv[0]);
            return 1;
        }
    }
    
    configureThreads();

    printf("Cholesky Decomposition Benchmark\n");
    printf("Matrix size: %zu x %zu\n", n, n);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");
    
    // Allocate matrix
    std::vector<double> A(n * n);
    std::vector<double> A_orig;
    
    // Generate positive definite matrix
    printf("Generating positive definite matrix...\n");
    generatePositiveDefiniteMatrix(A, n);
    
    if (validate) {
        A_orig = A; // Save original for validation
    }
    
    // Perform Cholesky decomposition
    printf("Computing Cholesky decomposition...\n");
    auto start = std::chrono::high_resolution_clock::now();
    
    bool success = choleskyDecomposition(A, n);
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    
    if (!success) {
        printf("Cholesky decomposition failed\n");
        return 1;
    }
    
    printf("Computation time: %ld ms\n", duration.count());
    
    // Calculate GFLOPS (approximately n³/3 operations for Cholesky)
    double ops = (double)n * n * n / 3.0;
    double gflops = ops / (duration.count() / 1000.0) / 1e9;
    printf("Performance: %.3f GFLOPS\n", gflops);
    
    // Print results for external validation
    if (printResults) {
        print_results(A, "CholeskyL");
    }
    
    // Validation
    if (validate) {
        printf("Validating result...\n");
        bool valid = validateCholesky(A, A_orig, n);
        
        if (valid) {
            printf("Validation: PASSED\n");
            return 0;
        } else {
            printf("Validation: FAILED\n");
            return 1;
        }
    }
    
    return 0;
}
