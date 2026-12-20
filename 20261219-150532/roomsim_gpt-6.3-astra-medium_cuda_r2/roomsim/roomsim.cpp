/**
 * Room Response Simulation Benchmark
 * 
 * This is a CUDA implementation of room impulse response
 * simulation using radiosity-based wave propagation. It models how sound/light
 * waves propagate between surfaces in a room by computing:
 * 
 * 1. Form factors (Kij) between all pairs of triangles based on visibility and geometry
 * 2. Wave propagation using radiosity equations with time delays (Tau)
 * 3. Distance estimation via cross-correlation of radiosity values
 * 
 * The implementation generates a procedural icosphere mesh to simulate a room.
 */

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>
#include <vector>

#include "../common/results_output.hpp"

// ============================================================================
// Types and Constants
// ============================================================================

using idx_t = uint32_t;
using val_t = float;

constexpr val_t PI = 3.14159265358979323846f;
constexpr val_t ZERO = 0.0f;
constexpr val_t ONE = 1.0f;
constexpr val_t WAVE_SPEED = 0.5f;        // Wave propagation speed (units per timestep)
constexpr val_t INV_WAVE_SPEED = 1.0f / WAVE_SPEED;
constexpr int NUM_RAYS = 16;              // Number of rays for visibility sampling
constexpr val_t INV_NUM_RAYS = 1.0f / NUM_RAYS;
constexpr val_t EPSILON = 1e-6f;

// ============================================================================
// Vector and Triangle Types
// ============================================================================

struct Vec3 {
    val_t x, y, z;

    __host__ __device__ constexpr Vec3() : x(0), y(0), z(0) {}
    __host__ __device__ constexpr Vec3(val_t x, val_t y, val_t z) : x(x), y(y), z(z) {}
    __host__ __device__ explicit constexpr Vec3(val_t v) : x(v), y(v), z(v) {}

    __host__ __device__ Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    __host__ __device__ Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    __host__ __device__ Vec3 operator*(val_t s) const { return {x * s, y * s, z * s}; }
    __host__ __device__ Vec3 operator/(val_t s) const { return {x / s, y / s, z / s}; }
    __host__ __device__ Vec3 operator-() const { return {-x, -y, -z}; }

    // Fix contraction order on both processors. Small rounding differences
    // can otherwise change the winning lag for long impulse responses.
    __host__ __device__ val_t dot(const Vec3& o) const {
        return fmaf(z, o.z, fmaf(x, o.x, y * o.y));
    }
    __host__ __device__ Vec3 cross(const Vec3& o) const {
#ifdef __CUDA_ARCH__
        return {fmaf(y, o.z, -__fmul_rn(z, o.y)), fmaf(z, o.x, -__fmul_rn(x, o.z)),
                fmaf(x, o.y, -__fmul_rn(y, o.x))};
#else
        return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
#endif
    }

    __host__ __device__ val_t squaredNorm() const { return dot(*this); }
    __host__ __device__ val_t norm() const { return sqrtf(squaredNorm()); }
    Vec3 normalized() const {
        val_t n = norm();
        return n > EPSILON ? *this / n : Vec3();
    }

    bool operator==(const Vec3& o) const {
        return std::abs(x - o.x) < EPSILON && std::abs(y - o.y) < EPSILON && std::abs(z - o.z) < EPSILON;
    }
};

struct Triangle {
    Vec3 a, b, c;
    Vec3 _normal;

    Triangle() = default;
    Triangle(const Vec3& a, const Vec3& b, const Vec3& c)
        : a(a), b(b), c(c), _normal((b - a).cross(c - a).normalized()) {}

    Vec3 center() const { return (a + b + c) / 3.0f; }
    Vec3 normal() const { return _normal; }

    val_t area() const {
        Vec3 ab = b - a;
        Vec3 ac = c - a;
        return 0.5f * ab.cross(ac).norm();
    }

    bool operator==(const Triangle& o) const { return a == o.a && b == o.b && c == o.c; }
};

// ============================================================================
// Mesh Generation: Icosphere
// ============================================================================

// Subdivision preserves the five incident faces at the original vertices
// and adds six around each new midpoint.
struct IncidentFaces {
    int count = 0;
    int ids[6] = {};
};

class IcosphereMesh {
public:
    std::vector<Triangle> triangles;
    std::vector<int3> corners;
    std::vector<IncidentFaces> incident;

    IcosphereMesh(int subdivisions, val_t radius) {
        // Initial icosahedron vertices
        const val_t t = (1.0f + std::sqrt(5.0f)) / 2.0f;

        std::vector<Vec3> vertices = {
            Vec3(-1,  t,  0).normalized() * radius,
            Vec3( 1,  t,  0).normalized() * radius,
            Vec3(-1, -t,  0).normalized() * radius,
            Vec3( 1, -t,  0).normalized() * radius,
            Vec3( 0, -1,  t).normalized() * radius,
            Vec3( 0,  1,  t).normalized() * radius,
            Vec3( 0, -1, -t).normalized() * radius,
            Vec3( 0,  1, -t).normalized() * radius,
            Vec3( t,  0, -1).normalized() * radius,
            Vec3( t,  0,  1).normalized() * radius,
            Vec3(-t,  0, -1).normalized() * radius,
            Vec3(-t,  0,  1).normalized() * radius
        };

        // Initial icosahedron faces (20 triangles)
        std::vector<std::array<idx_t, 3>> faces = {
            {0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11},
            {1, 5, 9}, {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
            {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8}, {3, 8, 9},
            {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}
        };

        // Subdivide
        for (int i = 0; i < subdivisions; ++i) {
            std::vector<std::array<idx_t, 3>> newFaces;
            std::map<std::pair<idx_t, idx_t>, idx_t> midpointCache;

            auto getMidpoint = [&](idx_t i1, idx_t i2) -> idx_t {
                auto key = std::make_pair(std::min(i1, i2), std::max(i1, i2));
                auto it = midpointCache.find(key);
                if (it != midpointCache.end()) return it->second;

                Vec3 mid = (vertices[i1] + vertices[i2]) / 2.0f;
                mid = mid.normalized() * radius;
                idx_t idx = static_cast<idx_t>(vertices.size());
                vertices.push_back(mid);
                midpointCache[key] = idx;
                return idx;
            };

            for (const auto& face : faces) {
                idx_t a = getMidpoint(face[0], face[1]);
                idx_t b = getMidpoint(face[1], face[2]);
                idx_t c = getMidpoint(face[2], face[0]);

                newFaces.push_back({face[0], a, c});
                newFaces.push_back({face[1], b, a});
                newFaces.push_back({face[2], c, b});
                newFaces.push_back({a, b, c});
            }
            faces = std::move(newFaces);
        }

        // Build triangles (normals pointing inward for a "room")
        triangles.reserve(faces.size());
        corners.reserve(faces.size());
        incident.resize(vertices.size());
        for (const auto& face : faces) {
            for (idx_t v : face) {
                auto& list = incident[v];
                list.ids[list.count++] = triangles.size();
            }
            corners.push_back(make_int3(face[2], face[1], face[0]));
            // Reverse winding to make normals point inward
            triangles.emplace_back(vertices[face[2]], vertices[face[1]], vertices[face[0]]);
        }
    }
};

// ============================================================================
static void checkCuda(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) {
        fprintf(stderr, "%s failed: %s\n", operation, cudaGetErrorString(result));
        std::exit(EXIT_FAILURE);
    }
}
#define CUDA_CHECK(call) checkCuda((call), #call)

template<class T>
struct DeviceBuffer {
    T* data = nullptr;
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t count) { allocate(count); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { if (data) cudaFree(data); }

    void allocate(size_t count, bool managed = false) {
        if (!count) return;
        if (managed) CUDA_CHECK(cudaMallocManaged(&data, count * sizeof(T)));
        else CUDA_CHECK(cudaMalloc(&data, count * sizeof(T)));
    }
};

// The MT19937 recurrence depends on the preceding 624 words. Save a
// checkpoint every 16 twists so blocks can expand disjoint pieces of the
// original random stream independently, without transferring every sample.
constexpr int MT_SIZE = 624;
constexpr int TWISTS = 16;
constexpr int CHUNK_WORDS = MT_SIZE * TWISTS;
constexpr int PAIR_WORDS = 4 * NUM_RAYS;
static_assert(CHUNK_WORDS % PAIR_WORDS == 0);

__host__ __device__ inline uint32_t twist(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t bits = (a & 0x80000000u) | (b & 0x7fffffffu);
    return c ^ (bits >> 1) ^ ((0u - (bits & 1u)) & 0x9908b0dfu);
}

struct RandomStream {
    alignas(64) uint32_t words[MT_SIZE];
    int offset = 0;

    explicit RandomStream(uint32_t seed) {
        words[0] = seed;
        for (unsigned i = 1; i < MT_SIZE; ++i) {
            uint32_t x = words[i - 1];
            words[i] = 1812433253u * (x ^ (x >> 30)) + i;
        }
    }

    void advance() {
        for (int k = 0; k < TWISTS; ++k) {
            for (int i = 0; i < 227; ++i)
                words[i] = twist(words[i], words[i + 1], words[i + 397]);
            for (int i = 227; i < 623; ++i)
                words[i] = twist(words[i], words[i + 1], words[i - 227]);
            words[623] = twist(words[623], words[0], words[396]);
        }
    }

    int checkpoints(uint32_t* dest, int pairs) {
        int end = offset + pairs * PAIR_WORDS;
        int chunks = (end + CHUNK_WORDS - 1) / CHUNK_WORDS;
        for (int i = 0; i < chunks; ++i) {
            memcpy(dest + i * MT_SIZE, words, sizeof(words));
            if ((i + 1) * CHUNK_WORDS <= end) advance();
        }
        offset = end % CHUNK_WORDS;
        return chunks;
    }
};

// Three groups of 208 cover one twist. A fourth slot lets each group
// finish reading its inputs before the next group overwrites them.
constexpr int GROUP = MT_SIZE / 3;
__global__ void expandRandom(const uint32_t* checkpoints, float* samples) {
    __shared__ uint32_t ring[4 * GROUP];
    int lane = threadIdx.x;
    for (int i = lane; i < MT_SIZE; i += GROUP)
        ring[i] = checkpoints[blockIdx.x * MT_SIZE + i];
    #pragma unroll 4
    for (int step = 0; step < 3 * TWISTS; ++step) {
        __syncthreads();
        int i = (step % 4) * GROUP + lane;
        uint32_t x = twist(ring[i], ring[(i + 1) % (4 * GROUP)],
                           ring[(i + 397) % (4 * GROUP)]);
        ring[((step + 3) % 4) * GROUP + lane] = x;
        x ^= x >> 11;
        x ^= (x << 7) & 0x9d2c5680u;
        x ^= (x << 15) & 0xefc60000u;
        x ^= x >> 18;
        samples[blockIdx.x * CHUNK_WORDS + step * GROUP + lane] =
            fminf(__uint2float_rn(x) * 0x1p-32f, 0x1.fffffep-1f);
    }
}

struct Face {
    Vec3 a, ab, ac, normal, center;
    float area;
    int3 corners;
};

// One bit per pair. Prefix sums of the mask populations give the
// position in the serial RNG stream after backface culling.
__global__ void classify(const Face* faces, int n, size_t first, int count,
                         unsigned* masks, int* populations) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    size_t pair = first + p;
    int i = pair / n, j = pair % n;
    bool active = p < count && i != j && faces[i].normal.dot(faces[j].normal) <= 0.99f;
    unsigned mask = __ballot_sync(0xffffffff, active);
    if ((p & 31) == 0 && p < count) {
        masks[p / 32] = mask;
        populations[p / 32] = __popc(mask);
    }
}

__device__ Vec3 samplePoint(const Face& face, float u, float v, int& boundary) {
    if (u + v > ONE) {
        u = ONE - u;
        v = ONE - v;
    }
    float w = ONE - u - v;
    // On the convex mesh only endpoints rounded onto or across an edge
    // can hit a third face. Use a conservative barycentric margin even
    // for the smallest faces, then test the nearest vertex's entire fan.
    boundary = -1;
    if (fminf(w, fminf(u, v)) < 0.0005f)
        boundary = w >= u && w >= v ? face.corners.x : u >= v ? face.corners.y : face.corners.z;
    return face.a + face.ab * u + face.ac * v;
}

__device__ bool blocked(const Face* faces, const IncidentFaces& fan, int i, int j,
                        Vec3 origin, Vec3 dir, float length) {
    for (int k = 0; k < fan.count; ++k) {
        int id = fan.ids[k];
        if (id == i || id == j) continue;
        const Face& t = faces[id];
        Vec3 p = dir.cross(t.ac);
        float det = t.ab.dot(p);
        if (fabsf(det) < EPSILON) continue;
        float inv = ONE / det;
        Vec3 delta = origin - t.a;
        float u = delta.dot(p) * inv;
        if (u < ZERO || u > ONE) continue;
        Vec3 q = delta.cross(t.ab);
        float v = dir.dot(q) * inv;
        if (v < ZERO || u + v > ONE) continue;
        float dist = t.ac.dot(q) * inv;
        if (dist > EPSILON && dist < length - EPSILON) return true;
    }
    return false;
}

constexpr int THREADS = 256;
__global__ void formFactors(const Face* faces, const IncidentFaces* incident, int n, size_t first, int count,
                            const unsigned* masks, const int* offsets,
                            const float4* samples, float* weights, uint8_t* delays,
                            unsigned long long* nonzero) {
    int p = (blockIdx.x * THREADS + threadIdx.x) / NUM_RAYS;
    int ray = threadIdx.x % NUM_RAYS;
    if (p >= count) return;
    unsigned mask = masks[p / 32];
    unsigned bit = 1u << (p & 31);
    size_t pair = first + p;
    int i = pair / n, j = pair % n;
    if (!(mask & bit)) {
        if (!ray) {
            weights[pair] = ZERO;
            delays[pair] = 0;
        }
        return;
    }
    int rank = offsets[p / 32] + __popc(mask & (bit - 1));
    float4 uv = samples[rank * NUM_RAYS + ray];
    Face receiver = faces[i], emitter = faces[j];
    int edgeA, edgeB;
    Vec3 a = samplePoint(receiver, uv.x, uv.y, edgeA);
    Vec3 b = samplePoint(emitter, uv.z, uv.w, edgeB);
    Vec3 v = b - a;
    float d2 = v.squaredNorm();
    float d = sqrtf(d2);
    float ci = v.dot(receiver.normal) / d;
    float cj = (-v).dot(emitter.normal) / d;
    float value = (d2 >= EPSILON && ci > ZERO && cj > ZERO)
                  ? (ci * cj) / (PI * d2) : ZERO;

    if (edgeA >= 0 || edgeB >= 0) {
        Vec3 dir = v / d;
        if ((edgeA >= 0 && blocked(faces, incident[edgeA], i, j, a, dir, d)) ||
            (edgeB >= 0 && blocked(faces, incident[edgeB], i, j, a, dir, d)))
            value = ZERO;
    }

    // Keep the original accumulation order within each half warp.
    __shared__ float contributions[THREADS];
    contributions[threadIdx.x] = value;
    __syncwarp(0xffffu << (threadIdx.x & 16));
    if (!ray) {
        float sum = ZERO;
        #pragma unroll
        for (int r = 0; r < NUM_RAYS; ++r)
            sum += contributions[threadIdx.x + r];
        float kij = sum * INV_NUM_RAYS;
        weights[pair] = fminf(kij * emitter.area, ONE);
        // Radius 10 and wave speed 0.5 bound all delays by 40.
        delays[pair] = static_cast<uint8_t>(ceilf((receiver.center - emitter.center).norm() * INV_WAVE_SPEED));
        if (nonzero && kij > EPSILON) atomicAdd(nonzero, 1ULL);
    }
}

struct SimulationState {
    size_t numTriangles, numTimesteps, sourceIndex;
    float reflectivity;
    DeviceBuffer<Face> faces;
    DeviceBuffer<IncidentFaces> incident;
    DeviceBuffer<float> weights, radiosity;
    DeviceBuffer<uint8_t> delays;
    DeviceBuffer<unsigned long long> nonzero;
    std::vector<float> distances;
};

void initializeSimulation(SimulationState& state, int subdivisions, size_t timesteps,
                          size_t sourceIdx, float reflectivity, bool validate) {
    IcosphereMesh mesh(subdivisions, 10.0f);
    size_t n = mesh.triangles.size();
    state.numTriangles = n;
    state.numTimesteps = timesteps;
    state.sourceIndex = sourceIdx % n;
    state.reflectivity = reflectivity;
    printf("Generated icosphere mesh with %zu triangles\n", n);

    std::vector<Face> faces;
    faces.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const Triangle& t = mesh.triangles[i];
        faces.push_back({t.a, t.b - t.a, t.c - t.a, t.normal(), t.center(), t.area(), mesh.corners[i]});
    }
    state.incident.allocate(mesh.incident.size());
    CUDA_CHECK(cudaMemcpy(state.incident.data, mesh.incident.data(),
                          mesh.incident.size() * sizeof(IncidentFaces), cudaMemcpyHostToDevice));
    state.faces.allocate(n);
    CUDA_CHECK(cudaMemcpy(state.faces.data, faces.data(), n * sizeof(Face), cudaMemcpyHostToDevice));
    state.radiosity.allocate(n * timesteps);
    // The highest subdivision can exceed device memory. Allow CUDA to
    // page the matrices in that case, reserving space for batch buffers.
    size_t available, total;
    CUDA_CHECK(cudaMemGetInfo(&available, &total));
    bool pageMatrices = n * n * (sizeof(float) + sizeof(uint8_t)) + (160u << 20) > available;
    state.weights.allocate(n * n, pageMatrices);
    state.delays.allocate(n * n, pageMatrices);
    state.distances.resize(n);
    if (validate) {
        state.nonzero.allocate(1);
        CUDA_CHECK(cudaMemset(state.nonzero.data, 0, sizeof(unsigned long long)));
    }
}

void computeFormFactors(SimulationState& state) {
    printf("Computing time delays (Tau)...\nComputing form factors (Kij)...\n");
    size_t n = state.numTriangles;
    int batch = std::min<size_t>(n * n, 1 << 19);
    int slots = (batch + 31) / 32 + 1;
    DeviceBuffer<unsigned> masks(2 * slots);
    DeviceBuffer<int> offsets(2 * slots);
    size_t bytes = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, bytes, offsets.data, offsets.data, slots));
    DeviceBuffer<char> scratch(bytes);
    int chunks = (batch * PAIR_WORDS + CHUNK_WORDS - 1) / CHUNK_WORDS + 1;
    std::vector<uint32_t> checkpoints(chunks * MT_SIZE);
    DeviceBuffer<uint32_t> seeds(checkpoints.size());
    DeviceBuffer<float> samples(chunks * CHUNK_WORDS);
    RandomStream rng(42);
    auto prepare = [&](size_t first, int slot) {
        int* prefix = offsets.data + slot;
        int count = std::min<size_t>(batch, n * n - first);
        int groups = (count + 31) / 32;
        classify<<<(count + THREADS - 1) / THREADS, THREADS>>>(
            state.faces.data, n, first, count, masks.data + slot, prefix);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemset(prefix + groups, 0, sizeof(int)));
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(scratch.data, bytes, prefix, prefix, groups + 1));
        int active;
        CUDA_CHECK(cudaMemcpy(&active, prefix + groups, sizeof(int), cudaMemcpyDeviceToHost));
        return active;
    };

    // Classify one batch ahead. While the GPU processes this batch the
    // host can generate the next checkpoints without waiting for a count.
    int slot = 0;
    int active = prepare(0, slot);
    for (size_t first = 0; first < n * n; first += batch) {
        int count = std::min<size_t>(batch, n * n - first);
        int start = rng.offset;
        int blocks = rng.checkpoints(checkpoints.data(), active);
        if (first + batch < n * n) active = prepare(first + batch, slots - slot);
        if (blocks) {
            CUDA_CHECK(cudaMemcpy(seeds.data, checkpoints.data(), blocks * MT_SIZE * sizeof(uint32_t),
                                  cudaMemcpyHostToDevice));
            expandRandom<<<blocks, GROUP>>>(seeds.data, samples.data);
            CUDA_CHECK(cudaGetLastError());
        }
        formFactors<<<(count * NUM_RAYS + THREADS - 1) / THREADS, THREADS>>>(
            state.faces.data, state.incident.data, n, first, count, masks.data + slot, offsets.data + slot,
            reinterpret_cast<float4*>(samples.data + start), state.weights.data,
            state.delays.data, state.nonzero.data);
        slot = slots - slot;
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    printf("  Progress: %zu/%zu triangles\n", n, n);
}

// A warp gathers a tile of delayed contributions for one receiver.
// Lane zero folds the tile in emitter order to preserve float rounding.
__global__ void propagate(const float* __restrict__ weights, const uint8_t* __restrict__ delays,
                          float* rad, int n, int t, int source, float rho, bool emitting) {
    constexpr int TILE = 128;
    __shared__ float tile[4][TILE];
    int warp = threadIdx.y;
    int lane = threadIdx.x;
    int i = blockIdx.x * 4 + warp;
    if (i >= n) return;
    float sum = ZERO;
    for (int base = 0; base < n; base += TILE) {
        #pragma unroll
        for (int r = 0; r < TILE; r += 32) {
            int j = base + r + lane;
            float value = ZERO;
            if (j < n) {
                size_t k = size_t(i) * n + j;
                int delay = delays[k];
                float weight = weights[k];
                if (delay && delay <= t) {
                    float energy = rad[size_t(t - delay) * n + j];
                    if (energy > ZERO) value = __fmul_rn(weight, energy);
                }
            }
            tile[warp][r + lane] = value;
        }
        __syncwarp();
        if (!lane) {
            #pragma unroll
            for (int r = 0; r < TILE; ++r) sum += tile[warp][r];
        }
        __syncwarp();
    }
    if (!lane) rad[size_t(t) * n + i] = rho * sum + float(emitting && i == source);
}

void runSimulation(SimulationState& state) {
    printf("Running wave propagation simulation...\n");
    int n = state.numTriangles;
    // Successive kernels in one stream give a global timestep barrier.
    for (size_t t = 0; t < state.numTimesteps; ++t) {
        propagate<<<(n + 3) / 4, dim3(32, 4)>>>(state.weights.data, state.delays.data,
            state.radiosity.data, n, t, state.sourceIndex, state.reflectivity, t < state.numTimesteps / 2);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    if (state.numTimesteps)
        printf("  Timestep %zu/%zu\n", state.numTimesteps, state.numTimesteps);
}

// A thread computes one lag for one receiver. Across each warp, reads
// of the source are broadcasts and receiver histories are coalesced.
__global__ void correlate(const float* rad, float* distances, int n, int steps, int source) {
    int i = blockIdx.x * 32 + threadIdx.x;
    if (i >= n) return;
    float best = ZERO;
    int delay = 0;
    for (int lag = threadIdx.y; lag < steps; lag += blockDim.y) {
        float sum = ZERO;
        for (int tt = lag; tt < steps; ++tt) {
            float s = rad[size_t(tt - lag) * n + source];
            float b = rad[size_t(tt) * n + i];
            sum += __fmul_rn(s, b);
        }
        if (sum > best) {
            best = sum;
            delay = lag;
        }
    }
    __shared__ float scores[16][32];
    __shared__ int lags[16][32];
    scores[threadIdx.y][threadIdx.x] = best;
    lags[threadIdx.y][threadIdx.x] = delay;
    __syncthreads();
    if (threadIdx.y == 0) {
        for (int y = 1; y < 16; ++y) {
            float score = scores[y][threadIdx.x];
            int lag = lags[y][threadIdx.x];
            if (score > best || (score == best && lag < delay)) {
                best = score;
                delay = lag;
            }
        }
        distances[i] = WAVE_SPEED * delay;
    }
}

void computeDistances(SimulationState& state) {
    printf("Computing distances via cross-correlation...\n");
    int n = state.numTriangles;
    DeviceBuffer<float> distances(n);
    correlate<<<(n + 31) / 32, dim3(32, 16)>>>(state.radiosity.data, distances.data, n,
                                               state.numTimesteps, state.sourceIndex);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(state.distances.data(), distances.data, n * sizeof(float), cudaMemcpyDeviceToHost));
}

// ============================================================================
// Validation
// ============================================================================

__global__ void countReceivers(const float* rad, int n, int steps, int* received) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int t = 0; t < steps; ++t) {
        if (rad[size_t(t) * n + i] > EPSILON) {
            atomicAdd(received, 1);
            return;
        }
    }
}

bool validateResults(const SimulationState& state) {
    printf("\nValidation:\n");

    // Check that distances are non-negative
    bool allNonNegative = true;
    val_t minDist = std::numeric_limits<val_t>::max();
    val_t maxDist = std::numeric_limits<val_t>::lowest();
    val_t sumDist = ZERO;
    int nonZeroCount = 0;

    for (size_t i = 0; i < state.numTriangles; ++i) {
        val_t d = state.distances[i];
        if (d < 0) {
            allNonNegative = false;
            printf("  ERROR: Negative distance at triangle %zu: %f\n", i, d);
        }
        if (!std::isfinite(d)) {
            printf("  ERROR: Non-finite distance at triangle %zu: %f\n", i, d);
            return false;
        }
        minDist = std::min(minDist, d);
        maxDist = std::max(maxDist, d);
        sumDist += d;
        if (d > EPSILON) nonZeroCount++;
    }

    printf("  Distance range: [%.4f, %.4f]\n", minDist, maxDist);
    printf("  Average distance: %.4f\n", sumDist / static_cast<val_t>(state.numTriangles));
    printf("  Non-zero distances: %d/%zu\n", nonZeroCount, state.numTriangles);

    // Check source distance is zero or very small
    val_t srcDist = state.distances[state.sourceIndex];
    if (srcDist > WAVE_SPEED * 2) {
        printf("  WARNING: Source triangle distance is non-zero: %.4f\n", srcDist);
    }

    // Check radiosity propagation (some triangles should have received energy)
    DeviceBuffer<int> received(1);
    CUDA_CHECK(cudaMemset(received.data, 0, sizeof(int)));
    countReceivers<<<(state.numTriangles + THREADS - 1) / THREADS, THREADS>>>(
        state.radiosity.data, state.numTriangles, state.numTimesteps, received.data);
    CUDA_CHECK(cudaGetLastError());
    int receivedEnergy;
    CUDA_CHECK(cudaMemcpy(&receivedEnergy, received.data, sizeof(int), cudaMemcpyDeviceToHost));

    printf("  Triangles receiving energy: %d/%zu\n", receivedEnergy, state.numTriangles);

    if (receivedEnergy == 0) {
        printf("  ERROR: No triangles received energy - simulation failed\n");
        return false;
    }

    // Check Kij matrix (should have some non-zero entries)
    unsigned long long nonZeroKij;
    CUDA_CHECK(cudaMemcpy(&nonZeroKij, state.nonzero.data, sizeof(nonZeroKij), cudaMemcpyDeviceToHost));
    printf("  Non-zero form factors: %llu/%zu (%.2f%%)\n",
           nonZeroKij, state.numTriangles * state.numTriangles,
           100.0f * nonZeroKij / static_cast<val_t>(state.numTriangles * state.numTriangles));

    if (nonZeroKij == 0) {
        printf("  ERROR: All form factors are zero - visibility computation failed\n");
        return false;
    }

    if (!allNonNegative) {
        return false;
    }

    printf("  Validation: PASSED\n");
    return true;
}

// ============================================================================
// Hash for Verification
// ============================================================================

uint64_t computeHash(const SimulationState& state) {
    uint64_t hash = 0;
    for (size_t i = 0; i < state.numTriangles; ++i) {
        uint32_t bits;
        memcpy(&bits, &state.distances[i], sizeof(bits));
        hash ^= (static_cast<uint64_t>(bits) + i) * 0x9e3779b97f4a7c15ULL;
    }
    return hash;
}

// ============================================================================
// Helper: Compute subdivision level from target triangle count
// ============================================================================

int getSubdivisionsForTriangleCount(int targetTriangles) {
    // Icosphere: 20 triangles initially, 4x per subdivision
    // subdivisions: 0->20, 1->80, 2->320, 3->1280, 4->5120, 5->20480
    int subdivisions = 0;
    int triangles = 20;
    while (triangles < targetTriangles && subdivisions < 6) {
        subdivisions++;
        triangles *= 4;
    }
    return subdivisions;
}

// ============================================================================
// Main
// ============================================================================

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Target number of triangles (default: 320)\n");
    printf("               Actual count will be rounded to nearest icosphere level:\n");
    printf("               20, 80, 320, 1280, 5120, 20480\n");
    printf("  -t <num>     Number of timesteps (default: 50)\n");
    printf("  -s <num>     Source triangle index (default: 0)\n");
    printf("  -r <val>     Reflectivity 0.0-1.0 (default: 0.8)\n");
    printf("  -v           Enable validation\n");
    printf("  -o           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int main(int argc, char** argv) {
    int targetTriangles = 320;
    int timesteps = 50;
    int sourceIdx = 0;
    val_t reflectivity = 0.8f;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            targetTriangles = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) {
            timesteps = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-s") == 0 && i + 1 < argc) {
            sourceIdx = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-r") == 0 && i + 1 < argc) {
            reflectivity = static_cast<val_t>(atof(argv[++i]));
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-o") == 0) {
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

    int subdivisions = getSubdivisionsForTriangleCount(targetTriangles);

    printf("Room Response Simulation Benchmark\n");
    printf("===================================\n");
    printf("Target triangles: %d (using %d subdivisions)\n", targetTriangles, subdivisions);
    printf("Timesteps: %d\n", timesteps);
    printf("Source triangle: %d\n", sourceIdx);
    printf("Reflectivity: %.2f\n", reflectivity);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");
    printf("\n");

    // Initialize
    SimulationState state;
    initializeSimulation(state, subdivisions, static_cast<size_t>(timesteps),
                         static_cast<size_t>(sourceIdx), reflectivity, validate);

    printf("\n");

    // Precomputation
    auto startPre = std::chrono::high_resolution_clock::now();

    computeFormFactors(state);

    auto endPre = std::chrono::high_resolution_clock::now();
    auto preDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endPre - startPre).count();

    printf("Precomputation time: %ld ms\n", preDuration);
    printf("\n");

    // Simulation
    auto startSim = std::chrono::high_resolution_clock::now();

    runSimulation(state);

    auto endSim = std::chrono::high_resolution_clock::now();
    auto simDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endSim - startSim).count();

    printf("Simulation time: %ld ms\n", simDuration);
    printf("\n");

    // Distance computation
    auto startDist = std::chrono::high_resolution_clock::now();

    computeDistances(state);

    auto endDist = std::chrono::high_resolution_clock::now();
    auto distDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endDist - startDist).count();

    printf("Distance computation time: %ld ms\n", distDuration);
    printf("\n");

    // Total time
    long totalTime = preDuration + simDuration + distDuration;
    printf("Total computation time: %ld ms\n", totalTime);

    // Performance metrics
    size_t n = state.numTriangles;
    size_t t = state.numTimesteps;
    double kijOps = static_cast<double>(n * n);
    double simOps = static_cast<double>(n * n * t);
    double distOps = static_cast<double>(n * t * t);

    printf("\nPerformance:\n");
    printf("  Triangles: %zu\n", n);
    printf("  Timesteps: %zu\n", t);
    printf("  Form factor computations: %.2e\n", kijOps);
    printf("  Simulation operations: %.2e\n", simOps);
    printf("  Distance computations: %.2e\n", distOps);
    printf("  Total time per triangle: %.4f ms\n", static_cast<double>(totalTime) / n);

    // Persistent pair matrices and radiosity history
    size_t memKij = n * n * sizeof(val_t);
    size_t memTau = n * n * sizeof(uint8_t);
    size_t memRad = t * n * sizeof(val_t);
    size_t totalMem = memKij + memTau + memRad;
    printf("  Memory usage: %.2f MB\n", totalMem / (1024.0 * 1024.0));

    // Hash
    uint64_t hash = computeHash(state);
    printf("  Result hash: %016lX\n", hash);
    printf("\n");
    
    // Print results for external validation
    if (printResults) {
        // Convert distances to double for output
        std::vector<double> distData(state.distances.begin(), state.distances.end());
        print_results(distData, "Distances");
    }

    // Validation
    if (validate) {
        if (!validateResults(state)) {
            return 1;
        }
    }

    return 0;
}
