#include <algorithm>
#include <cuda_runtime.h>
#include <mpi.h>
#include <omp.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../common/results_output.hpp"

constexpr double SOFTENING = 1e-9;
constexpr double DT = 0.01;

using Vec3 = double3;
static_assert(sizeof(Vec3) == 3 * sizeof(double));

void checkCuda(cudaError_t status, int line) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA failure at line %d: %s\n", line, cudaGetErrorString(status));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}
#define CUDA(call) checkCuda((call), __LINE__)

// Each lane owns one target. All lanes, including those past the last
// target, participate in staging each successive tile of source positions.
template<bool energy, int TILE>
__global__ void interact(const Vec3* __restrict__ pos, Vec3* __restrict__ next,
                         Vec3* __restrict__ vel, int n, int first, int count,
                         double* potential) {
    __shared__ Vec3 tile[TILE];
    const int k = blockIdx.x * TILE + threadIdx.x;
    const int i = first + k;
    const Vec3 p = k < count ? pos[i] : Vec3{};
    double fx = 0, fy = 0, fz = 0;
    for (int base = energy ? first + blockIdx.x * TILE : 0; base < n; base += TILE) {
        int j = base + threadIdx.x;
        if (j < n) tile[threadIdx.x] = pos[j];
        if constexpr (TILE == 32) __syncwarp();
        else __syncthreads();
        const int length = min(TILE, n - base);
        #pragma unroll 4
        for (int t = 0; t < length; ++t) {
            if (energy && base + t <= i) continue;
            const double dx = tile[t].x - p.x;
            const double dy = tile[t].y - p.y;
            const double dz = tile[t].z - p.z;
            const double d2 = fma(dz, dz, fma(dx, dx, dy * dy)) + SOFTENING;
            const double inv = __ddiv_rn(1.0, __dsqrt_rn(d2));
            if constexpr (energy) {
                fx -= inv;
            } else {
                const double inv3 = inv * inv * inv;
                fx = fma(dx, inv3, fx);
                fy = fma(dy, inv3, fy);
                fz = fma(dz, inv3, fz);
            }
        }
        if constexpr (TILE == 32) __syncwarp();
        else __syncthreads();
    }
    if (k >= count) return;
    if constexpr (energy) {
        potential[k] = fx;
    } else {
        Vec3 v = vel[k];
        // Round the velocity increments before adding, as in the CPU loop.
        v.x += __dmul_rn(DT, fx);
        v.y += __dmul_rn(DT, fy);
        v.z += __dmul_rn(DT, fz);
        vel[k] = v;
        next[k] = {fma(v.x, DT, p.x), fma(v.y, DT, p.y), fma(v.z, DT, p.z)};
    }
}

struct Device {
    int id, first, count;
    Vec3 *pos, *next, *vel;
};

// Smaller blocks spread short target ranges across more multiprocessors.
template<bool energy>
void launch(const Device& d, int n, double* sums = nullptr) {
    Vec3* output = energy ? nullptr : d.next;
    if (d.count < 12288) {
        interact<energy, 32><<<(d.count + 31) / 32, 32>>>(
            d.pos, output, d.vel, n, d.first, d.count, sums);
    } else {
        interact<energy, 128><<<(d.count + 127) / 128, 128>>>(
            d.pos, output, d.vel, n, d.first, d.count, sums);
    }
    CUDA(cudaGetLastError());
}

int boundary(int n, int part, int parts) {
    return static_cast<long long>(n) * part / parts;
}

// Validate that simulation produces finite, reasonable values
bool validateSimulation(const Vec3* pos, const Vec3* vel, int n) {
    for (int i = 0; i < n; ++i) {
        // Check for NaN or Inf values
        if (!std::isfinite(pos[i].x) || !std::isfinite(pos[i].y) || !std::isfinite(pos[i].z) ||
            !std::isfinite(vel[i].x) || !std::isfinite(vel[i].y) || !std::isfinite(vel[i].z)) {
            printf("Validation failed: found NaN or Inf value in body state\n");
            return false;
        }
        
        // Check for extreme values (bodies shouldn't fly off to infinity)
        const double maxPos = 1e6;
        const double maxVel = 1e6;
        if (std::abs(pos[i].x) > maxPos || std::abs(pos[i].y) > maxPos || std::abs(pos[i].z) > maxPos) {
            printf("Validation failed: body position exceeds reasonable bounds\n");
            return false;
        }
        if (std::abs(vel[i].x) > maxVel || std::abs(vel[i].y) > maxVel || std::abs(vel[i].z) > maxVel) {
            printf("Validation failed: body velocity exceeds reasonable bounds\n");
            return false;
        }
    }
    return true;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Number of bodies (default: 1024)\n");
    printf("  -s <num>     Number of simulation steps (default: 10)\n");
    printf("  -v           Enable validation (checks energy conservation)\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int run(int argc, char** argv, int rank, int ranks) {
    int numBodies = 1024;
    int numSteps = 10;
    bool validate = false;
    bool printResults = false;
    
    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            numBodies = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-s") == 0 && i + 1 < argc) {
            numSteps = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            if (!rank) printUsage(argv[0]);
            return 0;
        } else {
            if (!rank) printf("Unknown option: %s\n", argv[i]);
            if (!rank) printUsage(argv[0]);
            return 1;
        }
    }
    
    if (numBodies < 0) {
        if (!rank) fprintf(stderr, "Number of bodies must be nonnegative\n");
        return 1;
    }
    if (!rank) {
        printf("N-Body Simulation\n");
        printf("Number of bodies: %d\n", numBodies);
        printf("Number of steps: %d\n", numSteps);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int localRank, localSize, visible;
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_size(node, &localSize);
    MPI_Comm_free(&node);
    CUDA(cudaGetDeviceCount(&visible));
    if (!visible) {
        fprintf(stderr, "Rank %d has no CUDA device\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    const int n = numBodies;
    std::vector<int> offsets(ranks), counts(ranks);
    for (int r = 0; r < ranks; ++r) {
        offsets[r] = boundary(n, r, ranks);
        counts[r] = boundary(n, r + 1, ranks) - offsets[r];
    }
    const int first = offsets[rank], count = counts[rank];
    // Honor per-process GPU masks and split any extra GPUs among local ranks.
    const int available = 1 + (visible - 1 - localRank % visible) / localSize;
    const int workers = std::min(available, std::max(1, (count + 4095) / 4096));
    const bool distributed = ranks > 1 || workers > 1;
    std::vector<Device> devices(workers);
    Vec3* pos;
    const size_t bytes = sizeof(Vec3) * std::max(n, 1);
    CUDA(cudaSetDevice(localRank % visible));
    CUDA(cudaHostAlloc(&pos, bytes, cudaHostAllocPortable));
    // A faster GPU may finish while another is still reading the old snapshot.
    Vec3* updated = pos;
    if (workers > 1) CUDA(cudaHostAlloc(&updated, bytes, cudaHostAllocPortable));
    std::vector<Vec3> vel(std::max(1, rank ? count : n));

    MPI_Datatype vectorType;
    MPI_Type_contiguous(3, MPI_DOUBLE, &vectorType);
    MPI_Type_commit(&vectorType);
    // Overlap generation of the initial state with GPU allocation.
    #pragma omp parallel for num_threads(workers + 1) schedule(static)
    for (int w = -1; w < workers; ++w) {
        if (w == -1) {
            // Replay the same seeded sequence on every rank to avoid an initial broadcast.
            unsigned seed = 42;
            auto randomValue = [&]() { return 2.0 * (rand_r(&seed) / double(RAND_MAX)) - 1.0; };
            for (int i = 0; i < n; ++i) {
                pos[i] = {randomValue(), randomValue(), randomValue()};
                Vec3 v = {randomValue(), randomValue(), randomValue()};
                if (i >= first && i < first + count) vel[i - first] = v;
            }
            continue;
        }
        Device& d = devices[w];
        d.id = (localRank + w * localSize) % visible;
        d.first = first + boundary(count, w, workers);
        d.count = first + boundary(count, w + 1, workers) - d.first;
        if (!d.count) continue;
        CUDA(cudaSetDevice(d.id));
        CUDA(cudaMalloc(&d.pos, bytes));
        CUDA(cudaMalloc(&d.next, d.count * sizeof(Vec3)));
        CUDA(cudaMalloc(&d.vel, d.count * sizeof(Vec3)));
    }
    #pragma omp parallel for num_threads(workers) schedule(static)
    for (int w = 0; w < workers; ++w) {
        Device& d = devices[w];
        if (!d.count) continue;
        CUDA(cudaSetDevice(d.id));
        CUDA(cudaMemcpy(d.pos, pos, bytes, cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(d.vel, vel.data() + (d.first - first), d.count * sizeof(Vec3),
                        cudaMemcpyHostToDevice));
        CUDA(cudaDeviceSynchronize());
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    for (int step = 0; step < numSteps; ++step) {
        #pragma omp parallel for num_threads(workers) schedule(static) if(workers > 1)
        for (int w = 0; w < workers; ++w) {
            Device& d = devices[w];
            if (!d.count) continue;
            CUDA(cudaSetDevice(d.id));
            if (distributed && step)
                CUDA(cudaMemcpy(d.pos, pos, bytes, cudaMemcpyHostToDevice));
            launch<false>(d, n);
            if (!distributed) {
                std::swap(d.pos, d.next);
            } else if (step + 1 < numSteps || printResults || validate) {
                CUDA(cudaMemcpy(updated + d.first, d.next, d.count * sizeof(Vec3),
                                cudaMemcpyDeviceToHost));
            }
            if (step + 1 == numSteps) CUDA(cudaDeviceSynchronize());
        }
        if (workers > 1) std::swap(pos, updated);
        // Only positions are shared. Velocities stay with their owning device.
        if (ranks > 1 && (step + 1 < numSteps || validate))
            MPI_Allgatherv(MPI_IN_PLACE, 0, vectorType, pos, counts.data(),
                           offsets.data(), vectorType, MPI_COMM_WORLD);
    }
    double elapsed = MPI_Wtime() - start, duration;
    MPI_Reduce(&elapsed, &duration, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (!rank) printf("Simulation time: %ld ms\n", static_cast<long>(duration * 1000));

    std::vector<double> potential(validate ? std::max(1, rank ? count : n) : 0);
    #pragma omp parallel for num_threads(workers) schedule(static)
    for (int w = 0; w < workers; ++w) {
        Device& d = devices[w];
        if (!d.count) continue;
        CUDA(cudaSetDevice(d.id));
        const int offset = d.first - first;
        if (validate || printResults) {
            if (!distributed) CUDA(cudaMemcpy(pos, d.pos, bytes, cudaMemcpyDeviceToHost));
            CUDA(cudaMemcpy(vel.data() + offset, d.vel, d.count * sizeof(Vec3),
                            cudaMemcpyDeviceToHost));
        }
        if (validate) {
            if (distributed) CUDA(cudaMemcpy(d.pos, pos, bytes, cudaMemcpyHostToDevice));
            // Reuse the now idle output buffer for one potential sum per body.
            double* sums = reinterpret_cast<double*>(d.next);
            launch<true>(d, n, sums);
            CUDA(cudaMemcpy(potential.data() + offset, sums, d.count * sizeof(double),
                            cudaMemcpyDeviceToHost));
        }
        CUDA(cudaFree(d.vel));
        CUDA(cudaFree(d.next));
        CUDA(cudaFree(d.pos));
    }
    auto gather = [&](void* data, MPI_Datatype type) {
        MPI_Gatherv(rank ? data : MPI_IN_PLACE, count, type, data, counts.data(),
                    offsets.data(), type, 0, MPI_COMM_WORLD);
    };
    if (ranks > 1) {
        if (printResults && !validate && numSteps > 0)
            MPI_Gatherv(rank ? pos + first : MPI_IN_PLACE, count, vectorType, pos,
                        counts.data(), offsets.data(), vectorType, 0, MPI_COMM_WORLD);
        if (printResults || validate) gather(vel.data(), vectorType);
        if (validate) gather(potential.data(), MPI_DOUBLE);
    }
    MPI_Type_free(&vectorType);
    int result = 0;
    if (!rank && printResults) {
        std::vector<double> bodyData(size_t(n) * 6);
        #pragma omp parallel for if(n >= 16384) num_threads(std::min(omp_get_max_threads(), 16))
        for (int i = 0; i < n; ++i) {
            memcpy(bodyData.data() + size_t(i) * 6, pos + i, sizeof(Vec3));
            memcpy(bodyData.data() + size_t(i) * 6 + 3, vel.data() + i, sizeof(Vec3));
        }
        print_results(bodyData, "Bodies");
    }
    if (!rank && validate) {
        printf("Validating simulation results...\n");
        if (validateSimulation(pos, vel.data(), n)) {
            double energy = 0;
            for (int i = 0; i < n; ++i) {
                const Vec3 v = vel[i];
                energy += 0.5 * (v.x * v.x + v.y * v.y + v.z * v.z);
            }
            for (int i = 0; i < n; ++i) energy += potential[i];
            printf("Final energy: %.6f\nValidation: PASSED\n", energy);
        } else {
            printf("Validation: FAILED\n");
            result = 1;
        }
    }
    if (workers > 1) CUDA(cudaFreeHost(updated));
    CUDA(cudaFreeHost(pos));
    if (validate) MPI_Bcast(&result, 1, MPI_INT, 0, MPI_COMM_WORLD);
    return result;
}

int main(int argc, char** argv) {
    int provided, rank, ranks;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_SERIALIZED, &provided);
    if (provided < MPI_THREAD_SERIALIZED) MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    int result = run(argc, argv, rank, ranks);
    MPI_Finalize();
    return result;
}
