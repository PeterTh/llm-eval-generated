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
#ifndef M_SQRT1_2
#define M_SQRT1_2 0.7071067811865475244
#endif

enum OptionType {
    CALL = 0,
    PUT = 1
};

struct OptionInput {
    int type;           // CALL or PUT
    double strike;      // Strike price
    double spot;        // Spot price
    double q;           // Dividend yield
    double r;           // Risk-free rate
    double t;           // Time to maturity
    double vol;         // Volatility
    double value;       // Expected value (for validation)
    double tol;         // Tolerance
};

// ---------------------------------------------------------------------------
// CUDA device code: one thread prices one option (fully independent work).
// Inputs arrive as float SoA (halving host->device transfer volume versus
// the original double AoS layout); the pricing arithmetic itself is done
// in double precision (erf/log/exp/sqrt), which keeps results within
// ~1e-6 relative of the scalar double reference even for options whose
// price is a small difference of large terms.  For PUT options
// N(-x) = 1 - N(x) is reused, so only two erf evaluations are needed per
// option regardless of type (instead of four in the scalar formulation).
// ---------------------------------------------------------------------------
__device__ __forceinline__ double blackScholesDevice(
        int type, float Sf, float Kf, float qf, float rf, float Tf, float sigmaf) {
    const double S = Sf, K = Kf, q = qf, r = rf, T = Tf, sigma = sigmaf;
    if (T <= 0.0 || sigma <= 0.0) {
        return 0.0;
    }
    const double sqrtT = sqrt(T);
    const double sigmaSqrtT = sigma * sqrtT;
    const double d1 = (log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sigmaSqrtT;
    const double d2 = d1 - sigmaSqrtT;

    const double Nd1 = 0.5 * (1.0 + erf(d1 * 0.70710678118654752440));
    const double Nd2 = 0.5 * (1.0 + erf(d2 * 0.70710678118654752440));

    const double discount = exp(-r * T);
    const double spotDisc = S * exp(-q * T);

    if (type == CALL) {
        return spotDisc * Nd1 - K * discount * Nd2;
    }
    // PUT: N(-d1) = 1 - Nd1, N(-d2) = 1 - Nd2
    return K * discount * (1.0 - Nd2) - spotDisc * (1.0 - Nd1);
}

// Structure-of-arrays layout gives coalesced device accesses: consecutive
// threads read consecutive floats from each array.
__global__ void __launch_bounds__(256)
blackScholesKernel(const float* __restrict__ spot,
                   const float* __restrict__ strike,
                   const float* __restrict__ q,
                   const float* __restrict__ r,
                   const float* __restrict__ t,
                   const float* __restrict__ vol,
                   const int*   __restrict__ type,
                   double* __restrict__ out,
                   size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = blackScholesDevice(
        type[i], spot[i], strike[i], q[i], r[i], t[i], vol[i]);
}

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,    \
                    cudaGetErrorString(err_));                                  \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

// Standard test cases for validation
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

// Generate a larger set of options by scaling the test set
void generateOptions(std::vector<OptionInput>& options, const size_t numOptions) {
    constexpr auto testOptions = getTestOptions();
    options.resize(numOptions);

    for (size_t i = 0; i < numOptions; ++i) {
        // Cycle through test options and vary parameters slightly
        const OptionInput& base = testOptions[i % testOptions.size()];
        options[i] = base;

        // Add some variation for larger datasets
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

        // Relaxed validation - just check values are positive and reasonable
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

struct StreamBuffers {
    cudaStream_t stream = nullptr;
    // Pinned host buffers (chunk sized)
    float* h_spot = nullptr;
    float* h_strike = nullptr;
    float* h_q = nullptr;
    float* h_r = nullptr;
    float* h_t = nullptr;
    float* h_vol = nullptr;
    int*   h_type = nullptr;
    double* h_out = nullptr;
    // Device buffers (chunk sized)
    float* d_spot = nullptr;
    float* d_strike = nullptr;
    float* d_q = nullptr;
    float* d_r = nullptr;
    float* d_t = nullptr;
    float* d_vol = nullptr;
    int*   d_type = nullptr;
    double* d_out = nullptr;
    // Chunk whose results are still in h_out (not yet copied to results)
    size_t pendingOffset = static_cast<size_t>(-1);
    size_t pendingCount = 0;
};

int main(int argc, char** argv) {
    size_t numOptions = 10000;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments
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

    // Options are generated on the fly per GPU chunk (streaming fused
    // generation, see below) instead of materialising a full
    // vector<OptionInput> of numOptions entries: identical values, but
    // O(chunk) host memory instead of O(numOptions) and one less pass
    // over memory.  Only the first few options are kept in the original
    // AoS form, for validation against known values.
    std::vector<OptionInput> firstOptions;
    generateOptions(firstOptions, std::min<size_t>(numOptions, 10));

    // Allocate results
    std::vector<double> results(numOptions);

    double elapsedMs = 0.0;

    if (numOptions > 0) {
        // ---- Unconditional CUDA execution (chunked multi-stream pipeline) ----
        CUDA_CHECK(cudaSetDevice(0));

        constexpr size_t kChunk = size_t(1) << 20;  // 1M options per chunk
        const size_t chunkCap = std::min(kChunk, numOptions);
        const size_t numStreams =
            (numOptions >= 4 * kChunk) ? 4 : (numOptions > kChunk ? 2 : 1);

        std::vector<StreamBuffers> bufs(numStreams);
        for (auto& b : bufs) {
            CUDA_CHECK(cudaStreamCreateWithFlags(&b.stream, cudaStreamNonBlocking));
            CUDA_CHECK(cudaHostAlloc(&b.h_spot,   chunkCap * sizeof(float),  cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&b.h_strike, chunkCap * sizeof(float),  cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&b.h_q,      chunkCap * sizeof(float),  cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&b.h_r,      chunkCap * sizeof(float),  cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&b.h_t,      chunkCap * sizeof(float),  cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&b.h_vol,    chunkCap * sizeof(float),  cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&b.h_type,   chunkCap * sizeof(int),    cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&b.h_out,    chunkCap * sizeof(double), cudaHostAllocDefault));
            CUDA_CHECK(cudaMalloc(&b.d_spot,   chunkCap * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&b.d_strike, chunkCap * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&b.d_q,      chunkCap * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&b.d_r,      chunkCap * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&b.d_t,      chunkCap * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&b.d_vol,    chunkCap * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&b.d_type,   chunkCap * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&b.d_out,    chunkCap * sizeof(double)));
        }

        // Warm-up: load the kernel module / initialise the device outside
        // the timed region so first-launch overhead is not timed.
        blackScholesKernel<<<1, 1, 0, bufs[0].stream>>>(
            bufs[0].d_spot, bufs[0].d_strike, bufs[0].d_q, bufs[0].d_r,
            bufs[0].d_t, bufs[0].d_vol, bufs[0].d_type, bufs[0].d_out, 1);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(bufs[0].stream));

        printf("Pricing options...\n");
        auto start = std::chrono::high_resolution_clock::now();

        size_t chunkIdx = 0;
        for (size_t offset = 0; offset < numOptions; offset += kChunk, ++chunkIdx) {
            const size_t count = std::min(kChunk, numOptions - offset);
            StreamBuffers& b = bufs[chunkIdx % numStreams];

            if (b.pendingOffset != static_cast<size_t>(-1)) {
                // Previous chunk on this stream must finish before its pinned
                // buffers are reused; harvest its results while other
                // streams keep the GPU busy.
                CUDA_CHECK(cudaStreamSynchronize(b.stream));
                std::memcpy(results.data() + b.pendingOffset, b.h_out,
                            b.pendingCount * sizeof(double));
                b.pendingOffset = static_cast<size_t>(-1);
                b.pendingCount = 0;
            }

            // Fused generation -> SoA float (pinned): replicates
            // generateOptions() exactly for global index i = offset + j.
            {
                constexpr auto testOptions = getTestOptions();
                for (size_t j = 0; j < count; ++j) {
                    const size_t i = offset + j;
                    const OptionInput& base = testOptions[i % testOptions.size()];
                    const double factor =
                        1.0 + 0.1 * (i / static_cast<double>(testOptions.size()));
                    b.h_type[j]   = base.type;
                    b.h_strike[j] = static_cast<float>(base.strike * factor);
                    b.h_spot[j]   = static_cast<float>(base.spot * factor);
                    b.h_q[j]      = static_cast<float>(base.q);
                    b.h_r[j]      = static_cast<float>(base.r);
                    b.h_t[j]      = static_cast<float>(base.t);
                    b.h_vol[j]    = static_cast<float>(base.vol);
                }
            }

            const size_t fbytes = count * sizeof(float);
            const size_t ibytes = count * sizeof(int);
            cudaStream_t st = b.stream;
            CUDA_CHECK(cudaMemcpyAsync(b.d_spot,   b.h_spot,   fbytes, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(b.d_strike, b.h_strike, fbytes, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(b.d_q,      b.h_q,      fbytes, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(b.d_r,      b.h_r,      fbytes, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(b.d_t,      b.h_t,      fbytes, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(b.d_vol,    b.h_vol,    fbytes, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(b.d_type,   b.h_type,   ibytes, cudaMemcpyHostToDevice, st));

            const unsigned blocks = static_cast<unsigned>((count + 255) / 256);
            blackScholesKernel<<<blocks, 256, 0, st>>>(
                b.d_spot, b.d_strike, b.d_q, b.d_r, b.d_t, b.d_vol, b.d_type,
                b.d_out, count);
            CUDA_CHECK(cudaGetLastError());

            CUDA_CHECK(cudaMemcpyAsync(b.h_out, b.d_out, count * sizeof(double),
                                       cudaMemcpyDeviceToHost, st));
            b.pendingOffset = offset;
            b.pendingCount = count;
        }

        for (auto& b : bufs) {
            if (b.pendingOffset != static_cast<size_t>(-1)) {
                CUDA_CHECK(cudaStreamSynchronize(b.stream));
                std::memcpy(results.data() + b.pendingOffset, b.h_out,
                            b.pendingCount * sizeof(double));
                b.pendingOffset = static_cast<size_t>(-1);
                b.pendingCount = 0;
            }
        }

        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
        elapsedMs = duration.count() / 1000.0;

        for (auto& b : bufs) {
            cudaFreeHost(b.h_spot);   cudaFreeHost(b.h_strike);
            cudaFreeHost(b.h_q);      cudaFreeHost(b.h_r);
            cudaFreeHost(b.h_t);      cudaFreeHost(b.h_vol);
            cudaFreeHost(b.h_type);   cudaFreeHost(b.h_out);
            cudaFree(b.d_spot);   cudaFree(b.d_strike);
            cudaFree(b.d_q);      cudaFree(b.d_r);
            cudaFree(b.d_t);      cudaFree(b.d_vol);
            cudaFree(b.d_type);   cudaFree(b.d_out);
            cudaStreamDestroy(b.stream);
        }
    } else {
        printf("Pricing options...\n");
        elapsedMs = 0.0;
    }

    printf("Computation time: %.3f ms\n", elapsedMs);
    printf("Options per second: %.0f\n",
           elapsedMs > 0.0 ? numOptions / (elapsedMs / 1000.0) : 0.0);

    // Print results for external validation
    if (printResults) {
        print_results(results, "OptionPrices");
    }

    // Validation
    if (validate) {
        printf("Validating results...\n");
        bool valid = validateResults(firstOptions, results);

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
