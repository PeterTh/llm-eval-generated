#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "../common/results_output.hpp"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t _err = (expr);                                             \
        if (_err != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__,        \
                         __LINE__, cudaGetErrorString(_err));                  \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

enum OptionType {
    CALL = 0,
    PUT = 1
};

struct OptionInput {
    int type;
    double strike;
    double spot;
    double q;
    double r;
    double t;
    double vol;
    double value;
    double tol;
};

// ----------------------------- device code ---------------------------------
// Identical formula to the original serial code, in double precision:
//   d1 = (log(S/K) + (r-q+0.5*sigma^2)*T) / (sigma*sqrt(T)),  d2 = d1-sigma*sqrt(T)
//   CALL = S*exp(-qT)*N(d1) - K*exp(-rT)*N(d2)
//   PUT  = K*exp(-rT)*N(-d2) - S*exp(-qT)*N(-d1),  N(x)=0.5*(1+erf(x/sqrt(2)))
// Common subexpressions are hoisted; N(-x) is evaluated as 1-N(x).

__device__ __forceinline__ double cumulativeNormalD(const double x) {
    return 0.5 * (1.0 + erf(x * 0.70710678118654752440));
}

__global__ void __launch_bounds__(256)
blackScholesKernel(const int* __restrict__ types,
                   const double* __restrict__ strikes,
                   const double* __restrict__ spots,
                   const double* __restrict__ qs,
                   const double* __restrict__ rs,
                   const double* __restrict__ ts,
                   const double* __restrict__ vols,
                   double* __restrict__ out,
                   const int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const double T = ts[i];
    const double sigma = vols[i];
    if (T <= 0.0 || sigma <= 0.0) {
        out[i] = 0.0;
        return;
    }
    const double S = spots[i];
    const double K = strikes[i];
    const double r = rs[i];
    const double q = qs[i];

    const double sqrtT = sqrt(T);
    const double sigmaSqrtT = sigma * sqrtT;
    const double d1 = (log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sigmaSqrtT;
    const double d2 = d1 - sigmaSqrtT;

    const double Nd1 = cumulativeNormalD(d1);
    const double Nd2 = cumulativeNormalD(d2);
    const double discQ = exp(-q * T);
    const double discR = exp(-r * T);

    out[i] = (types[i] == CALL)
                 ? (S * discQ * Nd1 - K * discR * Nd2)
                 : (K * discR * (1.0 - Nd2) - S * discQ * (1.0 - Nd1));
}

__global__ void warmupKernel(double* p) {
    if (threadIdx.x == 0 && blockIdx.x == 0) p[0] = cumulativeNormalD(0.0);
}

// Standard test cases for validation (unchanged)
inline constexpr std::array<OptionInput, 7> getTestOptions() noexcept {
    return {{
        {CALL, 40.00, 42.00, 0.04, 0.08, 0.75, 0.35, 5.0975, 1.0e-3},
        {CALL, 100.00, 90.00, 0.10, 0.10, 0.10, 0.15, 0.0205, 1.0e-3},
        {CALL, 100.00, 100.00, 0.10, 0.10, 0.10, 0.15, 1.8734, 1.0e-3},
        {CALL, 100.00, 110.00, 0.10, 0.10, 0.10, 0.15, 9.9413, 1.0e-3},
        {PUT, 100.00, 90.00, 0.10, 0.10, 0.10, 0.15, 9.9210, 1.0e-3},
        {PUT, 100.00, 100.00, 0.10, 0.10, 0.10, 0.15, 1.8734, 1.0e-3},
        {PUT, 100.00, 110.00, 0.10, 0.10, 0.10, 0.15, 0.0408, 1.0e-3},
    }};
}

// Generate a larger set of options by scaling the test set (unchanged)
void generateOptions(std::vector<OptionInput>& options, const size_t numOptions) {
    constexpr auto testOptions = getTestOptions();
    options.resize(numOptions);

    for (size_t i = 0; i < numOptions; ++i) {
        const OptionInput& base = testOptions[i % testOptions.size()];
        options[i] = base;

        const double factor = 1.0 + 0.1 * (i / static_cast<double>(testOptions.size()));
        options[i].spot *= factor;
        options[i].strike *= factor;
    }
}

bool validateResults(const std::vector<OptionInput>& options,
                     const std::vector<double>& results) {
    bool allPassed = true;
    const int numChecks = std::min(static_cast<size_t>(10), options.size());

    printf("Checking computed option prices:\n");
    for (int i = 0; i < numChecks; ++i) {
        const double computed = results[i];
        const double expected = options[i].value;
        const double error = fabs(computed - expected);
        const double relError = error / (fabs(expected) + 1e-10);

        printf("  Option %d: computed=%.4f, expected=%.4f, rel_error=%.4e\n",
               i, computed, expected, relError);

        if (computed < 0.0 || computed > 1000.0 || std::isnan(computed) || std::isinf(computed)) {
            printf("Validation failed at option %d: invalid value %.4f\n", i, computed);
            allPassed = false;
        }
    }

    return allPassed;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Number of options to price (default: 10000)\n");
    printf("  -v           Enable validation against known values\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

// ----------------------------- CUDA driver ---------------------------------
// Chunked streaming pipeline: options are converted AoS->SoA into pinned
// host buffers, copied asynchronously to the device, priced by one thread
// per option (coalesced SoA loads), and copied back -- overlapped across
// streams. Device memory stays bounded regardless of problem size.

namespace {

constexpr int kBlockSize = 256;
constexpr size_t kChunkSize = 1u << 18;   // 262144 options per chunk
constexpr int kNumStreams = 4;

constexpr size_t alignUp(size_t v, size_t a) { return (v + a - 1) / a * a; }

struct StreamBuf {
    char* h = nullptr;
    char* d = nullptr;
    cudaStream_t stream = nullptr;
};

// All allocation / context init / warm-up lives here, outside the timed region.
struct Workspace {
    std::vector<StreamBuf> bufs;
    size_t cap = 0;
    size_t dblOff = 0;
};

inline double* dblPtrOf(char* p, size_t off) {
    return reinterpret_cast<double*>(p + off);
}

Workspace initWorkspace(size_t n) {
    Workspace ws;
    if (n == 0) return ws;
    ws.cap = std::min(kChunkSize, n);
    // One contiguous block per buffer: [int type x cap][pad][7 double arrays x cap]
    // order: strike, spot, q, r, t, vol, out
    const size_t bufBytes = alignUp(ws.cap * sizeof(int), sizeof(double)) +
                            7 * ws.cap * sizeof(double);
    ws.dblOff = alignUp(ws.cap * sizeof(int), sizeof(double));
    ws.bufs.resize(kNumStreams);
    for (auto& b : ws.bufs) {
        CUDA_CHECK(cudaHostAlloc(&b.h, bufBytes, cudaHostAllocDefault));
        CUDA_CHECK(cudaMalloc(&b.d, bufBytes));
        CUDA_CHECK(cudaStreamCreateWithFlags(&b.stream, cudaStreamNonBlocking));
    }
    double* tmp = dblPtrOf(ws.bufs[0].d, ws.dblOff + 6 * ws.cap * sizeof(double));
    warmupKernel<<<1, 1, 0, ws.bufs[0].stream>>>(tmp);
    CUDA_CHECK(cudaStreamSynchronize(ws.bufs[0].stream));
    return ws;
}

void destroyWorkspace(Workspace& ws) {
    for (auto& b : ws.bufs) {
        CUDA_CHECK(cudaStreamDestroy(b.stream));
        CUDA_CHECK(cudaFree(b.d));
        CUDA_CHECK(cudaFreeHost(b.h));
    }
    ws.bufs.clear();
}

void priceOptionsCuda(const std::vector<OptionInput>& options,
                      std::vector<double>& results, Workspace& ws) {
    const size_t n = options.size();
    if (n == 0) return;
    const size_t totalChunks = (n + kChunkSize - 1) / kChunkSize;
    const size_t cap = ws.cap;
    const size_t dblOff = ws.dblOff;
    auto& bufs = ws.bufs;
    // Arrays are laid out with a fixed `cap` stride, so a partial chunk must
    // still transfer the full buffer (only the first m entries of each array
    // are consumed by the kernel).
    const size_t bufBytes = dblOff + 7 * cap * sizeof(double);
    auto dblPtr = [](char* p, size_t off) -> double* {
        return reinterpret_cast<double*>(p + off);
    };
    std::vector<long long> lastChunk(kNumStreams, -1);

    for (size_t chunk = 0; chunk < totalChunks; ++chunk) {
        const int s = static_cast<int>(chunk % kNumStreams);
        StreamBuf& b = bufs[s];
        const size_t begin = chunk * kChunkSize;
        const size_t m = std::min(kChunkSize, n - begin);

        if (chunk >= static_cast<size_t>(kNumStreams)) {
            // Previous chunk on this stream is finished; harvest its results
            // before its pinned buffer is reused.
            CUDA_CHECK(cudaStreamSynchronize(b.stream));
            const size_t prevChunk = chunk - kNumStreams;
            const size_t prevBegin = prevChunk * kChunkSize;
            const size_t prevM = std::min(kChunkSize, n - prevBegin);
            const double* hOut = dblPtr(b.h, dblOff + 6 * cap * sizeof(double));
            std::memcpy(results.data() + prevBegin, hOut, prevM * sizeof(double));
        }

        // AoS -> SoA into pinned memory (overlaps GPU work on other streams).
        int* hType = reinterpret_cast<int*>(b.h);
        double* hStrike = dblPtr(b.h, dblOff + 0 * cap * sizeof(double));
        double* hSpot   = dblPtr(b.h, dblOff + 1 * cap * sizeof(double));
        double* hQ      = dblPtr(b.h, dblOff + 2 * cap * sizeof(double));
        double* hR      = dblPtr(b.h, dblOff + 3 * cap * sizeof(double));
        double* hT      = dblPtr(b.h, dblOff + 4 * cap * sizeof(double));
        double* hVol    = dblPtr(b.h, dblOff + 5 * cap * sizeof(double));
        for (size_t i = 0; i < m; ++i) {
            const OptionInput& o = options[begin + i];
            hType[i] = o.type;
            hStrike[i] = o.strike;
            hSpot[i] = o.spot;
            hQ[i] = o.q;
            hR[i] = o.r;
            hT[i] = o.t;
            hVol[i] = o.vol;
        }

        const int* dType = reinterpret_cast<const int*>(b.d);
        const double* dBase = dblPtr(b.d, dblOff);
        double* dOut = dblPtr(b.d, dblOff + 6 * cap * sizeof(double));
        double* hOut = dblPtr(b.h, dblOff + 6 * cap * sizeof(double));

        CUDA_CHECK(cudaMemcpyAsync(b.d, b.h, bufBytes,
                                   cudaMemcpyHostToDevice, b.stream));
        const int grid = static_cast<int>((m + kBlockSize - 1) / kBlockSize);
        blackScholesKernel<<<grid, kBlockSize, 0, b.stream>>>(
            dType, dBase + 0 * cap, dBase + 1 * cap, dBase + 2 * cap,
            dBase + 3 * cap, dBase + 4 * cap, dBase + 5 * cap, dOut,
            static_cast<int>(m));
        CUDA_CHECK(cudaMemcpyAsync(hOut, dOut, m * sizeof(double),
                                   cudaMemcpyDeviceToHost, b.stream));
        lastChunk[s] = static_cast<long long>(chunk);
    }

    for (int s = 0; s < kNumStreams; ++s) {
        CUDA_CHECK(cudaStreamSynchronize(bufs[s].stream));
        if (lastChunk[s] >= 0) {
            const size_t begin = static_cast<size_t>(lastChunk[s]) * kChunkSize;
            const size_t m = std::min(kChunkSize, n - begin);
            const double* hOut = dblPtr(bufs[s].h, dblOff + 6 * cap * sizeof(double));
            std::memcpy(results.data() + begin, hOut, m * sizeof(double));
        }
    }

}

}  // namespace

int main(int argc, char** argv) {
    size_t numOptions = 10000;
    bool validate = false;
    bool printResults = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            numOptions = atoll(argv[++i]);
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

    printf("Black-Scholes Option Pricing Benchmark\n");
    printf("Number of options: %zu\n", numOptions);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");

    std::vector<OptionInput> options;
    generateOptions(options, numOptions);

    std::vector<double> results(numOptions);

    // Unconditional CUDA execution (device init / no CPU fallback).
    CUDA_CHECK(cudaSetDevice(0));

    Workspace ws = initWorkspace(numOptions);

    printf("Pricing options...\n");
    auto start = std::chrono::high_resolution_clock::now();

    priceOptionsCuda(options, results, ws);

    auto end = std::chrono::high_resolution_clock::now();
    destroyWorkspace(ws);
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

    printf("Computation time: %.3f ms\n", duration.count() / 1000.0);
    if (duration.count() > 0) {
        printf("Options per second: %.0f\n", numOptions / (duration.count() / 1e6));
    } else {
        printf("Options per second: %.0f\n", 0.0);
    }

    if (printResults) {
        print_results(results, "OptionPrices");
    }

    if (validate) {
        printf("Validating results...\n");
        bool valid = validateResults(options, results);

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
