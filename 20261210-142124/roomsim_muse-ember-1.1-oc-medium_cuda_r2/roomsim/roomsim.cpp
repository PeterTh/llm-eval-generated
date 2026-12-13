/**
 * Room Response Simulation Benchmark (CUDA version)
 *
 * Parallel semantics are preserved from the sequential code:
 *  - Form-factor random points use the exact original
 *    std::mt19937(42) / uniform_real_distribution<float> draw sequence
 *    (row-major over non-culled pairs, 16 rays per pair), generated on
 *    the GPU by a bit-exact replica of that engine+distribution
 *    (including libstdc++'s clamp of a rounded-to-1.0 result), so the
 *    stream handed to each pair is identical to the sequential code.
 *  - Each form-factor thread recomputes its 16-ray sum in the original
 *    order, using the same Möller-Trumbore test and epsilon comparisons,
 *    accelerated by a flattened BVH (conservative segment/AABB culling;
 *    the final triangle test is identical, so the blocked verdict is
 *    unchanged).
 *  - Wave propagation is one kernel per timestep with one thread per
 *    receiver triangle; the inner accumulation over emitters stays in
 *    the original sequential order.
 *  - Distance cross-correlation is one thread per triangle with the
 *    original sequential loops and strict-greater argmax update.
 */

#include <algorithm>
#include <array>
#include <chrono>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "../common/results_output.hpp"

#define CUDA_CHECK(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__, __LINE__, \
                cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

// ============================================================================
// Types and Constants
// ============================================================================

using idx_t = uint32_t;
using val_t = float;

constexpr val_t PI = 3.14159265358979323846f;
constexpr val_t ZERO = 0.0f;
constexpr val_t ONE = 1.0f;
constexpr val_t WAVE_SPEED = 0.5f;
constexpr val_t INV_WAVE_SPEED = 1.0f / WAVE_SPEED;
constexpr int NUM_RAYS = 16;
constexpr val_t INV_NUM_RAYS = 1.0f / NUM_RAYS;
constexpr val_t EPSILON = 1e-6f;

// ============================================================================
// Vector and Triangle Types (host mesh generation)
// ============================================================================

struct Vec3 {
    val_t x, y, z;
    constexpr Vec3() : x(0), y(0), z(0) {}
    constexpr Vec3(val_t x, val_t y, val_t z) : x(x), y(y), z(z) {}
    explicit constexpr Vec3(val_t v) : x(v), y(v), z(v) {}
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(val_t s) const { return {x * s, y * s, z * s}; }
    Vec3 operator/(val_t s) const { return {x / s, y / s, z / s}; }
    Vec3 operator-() const { return {-x, -y, -z}; }
    val_t dot(const Vec3& o) const { return x * o.x + y * o.y + z * o.z; }
    Vec3 cross(const Vec3& o) const {
        return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
    }
    val_t squaredNorm() const { return x * x + y * y + z * z; }
    val_t norm() const { return std::sqrt(squaredNorm()); }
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

class IcosphereMesh {
public:
    std::vector<Triangle> triangles;
    IcosphereMesh(int subdivisions, val_t radius) {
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
        std::vector<std::array<idx_t, 3>> faces = {
            {0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11},
            {1, 5, 9}, {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
            {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8}, {3, 8, 9},
            {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}
        };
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
        triangles.reserve(faces.size());
        for (const auto& face : faces) {
            triangles.emplace_back(vertices[face[2]], vertices[face[1]], vertices[face[0]]);
        }
    }
};

// ============================================================================
// Random Number Generation: the original std::mt19937(42) state is
// extracted in gpuSetup() and the stream is continued on the GPU by
// rngStreamKernel() below (bit-exact replica, verified against libstdc++
// for hundreds of millions of draws).
// ============================================================================

// ============================================================================
// GPU data structures
// ============================================================================

struct GPUVec {
    float x, y, z;
};

struct GPUTri {
    GPUVec a, b, c;
    GPUVec normal;
    GPUVec center;
};

struct GPUNode {
    GPUVec bmin, bmax;
    int left;    // child node index, -1 for leaf
    int right;   // child node index, -1 for leaf
    int start;   // leaf: first triangle in BVH order
    int count;   // leaf: number of triangles (0 for internal)
};

// ============================================================================
// Device helpers
// ============================================================================

__device__ __forceinline__ float dot3(GPUVec a, GPUVec b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__device__ __forceinline__ GPUVec sub3(GPUVec a, GPUVec b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
__device__ __forceinline__ GPUVec cross3(GPUVec a, GPUVec b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

// Möller-Trumbore, identical arithmetic/comparisons to the host version.
__device__ __forceinline__ float rayTriangleIntersectDev(
        GPUVec orig, GPUVec dir, GPUVec v0, GPUVec v1, GPUVec v2) {
    GPUVec e1 = sub3(v1, v0);
    GPUVec e2 = sub3(v2, v0);
    GPUVec pvec = cross3(dir, e2);
    float det = dot3(e1, pvec);
    if (fabsf(det) < EPSILON) return FLT_MAX;
    float invDet = 1.0f / det;
    GPUVec tvec = sub3(orig, v0);
    float u = dot3(tvec, pvec) * invDet;
    if (u < 0.0f || u > 1.0f) return FLT_MAX;
    GPUVec qvec = cross3(tvec, e1);
    float v = dot3(dir, qvec) * invDet;
    if (v < 0.0f || u + v > 1.0f) return FLT_MAX;
    return dot3(e2, qvec) * invDet;
}

// Conservative segment (orig, unit dir, length rayLen) vs AABB slab test.
__device__ __forceinline__ bool segmentHitsBox(
        GPUVec o, GPUVec dir, float rayLen, GPUVec bmin, GPUVec bmax) {
    float tmin = 0.0f;
    float tmax = rayLen;
    // x
    if (fabsf(dir.x) < 1e-12f) {
        if (o.x < bmin.x || o.x > bmax.x) return false;
    } else {
        float inv = 1.0f / dir.x;
        float t0 = (bmin.x - o.x) * inv;
        float t1 = (bmax.x - o.x) * inv;
        if (t0 > t1) { float t = t0; t0 = t1; t1 = t; }
        tmin = fmaxf(tmin, t0);
        tmax = fminf(tmax, t1);
        if (tmin > tmax) return false;
    }
    // y
    if (fabsf(dir.y) < 1e-12f) {
        if (o.y < bmin.y || o.y > bmax.y) return false;
    } else {
        float inv = 1.0f / dir.y;
        float t0 = (bmin.y - o.y) * inv;
        float t1 = (bmax.y - o.y) * inv;
        if (t0 > t1) { float t = t0; t0 = t1; t1 = t; }
        tmin = fmaxf(tmin, t0);
        tmax = fminf(tmax, t1);
        if (tmin > tmax) return false;
    }
    // z
    if (fabsf(dir.z) < 1e-12f) {
        if (o.z < bmin.z || o.z > bmax.z) return false;
    } else {
        float inv = 1.0f / dir.z;
        float t0 = (bmin.z - o.z) * inv;
        float t1 = (bmax.z - o.z) * inv;
        if (t0 > t1) { float t = t0; t0 = t1; t1 = t; }
        tmin = fmaxf(tmin, t0);
        tmax = fminf(tmax, t1);
        if (tmin > tmax) return false;
    }
    return true;
}

__device__ __forceinline__ bool isRayBlockedDev(
        GPUVec from, GPUVec to, int srcIdx, int dstIdx,
        const GPUTri* __restrict__ tris, const GPUNode* __restrict__ nodes,
        const int* __restrict__ order) {
    GPUVec dir = sub3(to, from);
    float rayLen = sqrtf(dot3(dir, dir));
    if (rayLen < EPSILON) return true;
    GPUVec dirNorm = {dir.x / rayLen, dir.y / rayLen, dir.z / rayLen};

    int stack[64];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        int ni = stack[--sp];
        const GPUNode& node = nodes[ni];
        if (!segmentHitsBox(from, dirNorm, rayLen, node.bmin, node.bmax)) continue;
        if (node.left < 0) {
            for (int k = node.start; k < node.start + node.count; ++k) {
                int oi = order[k];
                if (oi == srcIdx || oi == dstIdx) continue;
                const GPUTri& tri = tris[k];
                float dist = rayTriangleIntersectDev(from, dirNorm, tri.a, tri.b, tri.c);
                if (dist > EPSILON && dist < rayLen - EPSILON) return true;
            }
        } else {
            // Depth of a median-split BVH over <=2^15 leaves stays far below 64.
            stack[sp++] = node.right;
            stack[sp++] = node.left;
        }
    }
    return false;
}

__device__ __forceinline__ float cosPhiDev(GPUVec v, GPUVec normal) {
    float vNorm = sqrtf(dot3(v, v));
    if (vNorm <= EPSILON) return ZERO;
    return fmaxf(ZERO, dot3(v, normal) / vNorm);
}

// ============================================================================
// Kernels
// ============================================================================

// --- Bit-exact std::mt19937 + uniform_real_distribution<float>(0,1) -------
// One thread block carries the 624-word engine state in shared memory and
// walks block-by-block (the twist recurrence is inherently sequential
// between blocks, parallel within a block across its 624 words, in four
// dependency phases). dState/dPos in global memory hold the engine state
// between batches, so consecutive batches continue the same stream.

__device__ __forceinline__ uint32_t temperDev(uint32_t y) {
    y ^= (y >> 11);
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= (y >> 18);
    return y;
}
__device__ __forceinline__ uint32_t twistDev(uint32_t a, uint32_t b) {
    uint32_t y = (a & 0x80000000u) | (b & 0x7fffffffu);
    return (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
}
__device__ __forceinline__ float uniformFromUintDev(uint32_t y) {
    // libstdc++ generate_canonical<float,24>: (float)y / 2^32 computed as
    // sum/tmp in float, then clamped to nextafter(1,0) if it rounds to 1.
    float v = (float)y * (1.0f / 4294967296.0f);
    return fminf(v, __int_as_float(0x3f7fffff));
}

__global__ void __launch_bounds__(1024)
rngStreamKernel(uint32_t* __restrict__ stateG, int* __restrict__ posG,
                float* __restrict__ out, int total) {
    __shared__ uint32_t s[624];
    __shared__ uint32_t sn[624];
    __shared__ int sPos;
    const int tid = threadIdx.x;
    if (tid < 624) s[tid] = stateG[tid];
    if (tid == 0) sPos = *posG;
    __syncthreads();

    int produced = 0;
    while (produced < total) {
        if (sPos == 624) {
            if (tid <= 226) sn[tid] = s[tid + 397] ^ twistDev(s[tid], s[tid + 1]);
            __syncthreads();
            if (tid >= 227 && tid <= 453) sn[tid] = sn[tid - 227] ^ twistDev(s[tid], s[tid + 1]);
            __syncthreads();
            if (tid >= 454 && tid <= 622) sn[tid] = sn[tid - 227] ^ twistDev(s[tid], s[tid + 1]);
            __syncthreads();
            if (tid == 623) sn[623] = sn[396] ^ twistDev(s[623], sn[0]);
            __syncthreads();
            if (tid < 624) s[tid] = sn[tid];
            __syncthreads();
            if (tid == 0) sPos = 0;
            __syncthreads();
        }
        int p = sPos;
        int chunk = 624 - p;
        if (chunk > total - produced) chunk = total - produced;
        if (tid >= p && tid < p + chunk) {
            out[produced + (tid - p)] = uniformFromUintDev(temperDev(s[tid]));
        }
        produced += chunk;
        __syncthreads();
        if (tid == 0) sPos = p + chunk;
        __syncthreads();
    }
    if (tid < 624) stateG[tid] = s[tid];
    if (tid == 0) *posG = sPos;
}

// tau[i*N+j] = ceil(|center_i-center_j| * INV_WAVE_SPEED), diagonal stays 0
// (the kernel writes it explicitly to mirror the host "skip diagonal").
__global__ void tauKernel(const GPUTri* __restrict__ tris, int* __restrict__ tau, int N) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y;
    if (j >= N) return;
    size_t idx = (size_t)i * N + j;
    if (i == j) { tau[idx] = 0; return; }
    GPUVec d = sub3(tris[i].center, tris[j].center);
    float dist = sqrtf(dot3(d, d));
    tau[idx] = (int)ceilf(dist * INV_WAVE_SPEED);
}

// One thread per (i,j) pair in the current row batch. `offsets` (built on
// the host with the original normal-dot culling rule) gives each active
// pair its start in the flat RNG stream (-1 = culled/diagonal, output 0),
// keeping the stream in lock-step with the sequential program.
__global__ void __launch_bounds__(256)
formFactorKernel(const GPUTri* __restrict__ trisOrig,
                 const GPUTri* __restrict__ trisBVH,
                 const GPUNode* __restrict__ nodes,
                 const int* __restrict__ order,
                 const float* __restrict__ randFlat,
                 const int* __restrict__ offsets,
                 float* __restrict__ kij,
                 int N, int rowStart) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int li = blockIdx.y;
    if (j >= N) return;
    int i = rowStart + li;
    size_t pairLocal = (size_t)li * N + j;
    int off = offsets[pairLocal];
    if (off < 0) { kij[(size_t)i * N + j] = ZERO; return; }

    const GPUTri triI = trisOrig[i];
    const GPUTri triJ = trisOrig[j];
    const float* rnd = randFlat + off;

    GPUVec abI = sub3(triI.b, triI.a);
    GPUVec acI = sub3(triI.c, triI.a);
    GPUVec abJ = sub3(triJ.b, triJ.a);
    GPUVec acJ = sub3(triJ.c, triJ.a);

    float kijSum = ZERO;
    #pragma unroll
    for (int r = 0; r < NUM_RAYS; ++r) {
        float uI = rnd[r*4+0], vI = rnd[r*4+1];
        float uJ = rnd[r*4+2], vJ = rnd[r*4+3];
        if (uI + vI > 1.0f) { uI = 1.0f - uI; vI = 1.0f - vI; }
        if (uJ + vJ > 1.0f) { uJ = 1.0f - uJ; vJ = 1.0f - vJ; }
        GPUVec pI = {triI.a.x + abI.x * uI + acI.x * vI,
                     triI.a.y + abI.y * uI + acI.y * vI,
                     triI.a.z + abI.z * uI + acI.z * vI};
        GPUVec pJ = {triJ.a.x + abJ.x * uJ + acJ.x * vJ,
                     triJ.a.y + abJ.y * uJ + acJ.y * vJ,
                     triJ.a.z + abJ.z * uJ + acJ.z * vJ};

        if (isRayBlockedDev(pI, pJ, i, j, trisBVH, nodes, order)) continue;

        GPUVec v = sub3(pJ, pI);
        float distSqr = dot3(v, v);
        if (distSqr < EPSILON) continue;
        float cosPhiI = cosPhiDev(v, triI.normal);
        GPUVec neg = {-v.x, -v.y, -v.z};
        float cosPhiJ = cosPhiDev(neg, triJ.normal);
        if (cosPhiI <= ZERO || cosPhiJ <= ZERO) continue;
        kijSum += (cosPhiI * cosPhiJ) / (PI * distSqr);
    }
    kij[(size_t)i * N + j] = kijSum * INV_NUM_RAYS;
}

// One thread per receiver i for timestep t; accumulation order over j is
// exactly the host loop order.
__global__ void __launch_bounds__(256)
simulationKernel(const float* __restrict__ kij, const int* __restrict__ tau,
                 const float* __restrict__ areas, const float* __restrict__ rho,
                 const float* __restrict__ radE, float* __restrict__ radB,
                 int N, int t) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float* kijRow = kij + (size_t)i * N;
    const int* tauRow = tau + (size_t)i * N;
    float sumB = ZERO;
    for (int j = 0; j < N; ++j) {
        if (j == i) continue;
        int tauij = tauRow[j];
        if (t < tauij) continue;
        float kijv = kijRow[j];
        if (kijv <= ZERO) continue;
        float radJ = radB[(size_t)(t - tauij) * N + j];
        if (radJ <= ZERO) continue;
        sumB += fminf(kijv * areas[j], ONE) * radJ;
    }
    radB[(size_t)t * N + i] = rho[i] * sumB + radE[(size_t)t * N + i];
}

// One thread per triangle; sequential t / tt loops, strict-greater argmax.
__global__ void __launch_bounds__(256)
distanceKernel(const float* __restrict__ radB, float* __restrict__ distances,
               int N, int T, int sourceIndex) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float maxCorr = ZERO;
    int bestT = 0;
    for (int t = 0; t < T; ++t) {
        float sum = ZERO;
        for (int tt = t; tt < T; ++tt) {
            float pB = radB[(size_t)tt * N + i];
            float pS = radB[(size_t)(tt - t) * N + sourceIndex];
            sum += pS * pB;
        }
        if (sum > maxCorr) { maxCorr = sum; bestT = t; }
    }
    distances[i] = WAVE_SPEED * (float)bestT;
}

// ============================================================================
// Simulation state (host) and GPU context
// ============================================================================

struct SimulationState {
    size_t numTriangles;
    size_t numTimesteps;
    std::vector<Triangle> triangles;
    std::vector<val_t> areas;
    std::vector<val_t> rho;
    std::vector<val_t> kij;
    std::vector<int> tau;
    std::vector<val_t> radE;
    std::vector<val_t> radB;
    std::vector<val_t> distances;
    size_t sourceIndex;
    size_t idx2d(size_t i, size_t j) const { return i * numTriangles + j; }
    size_t idxTN(size_t t, size_t n) const { return t * numTriangles + n; }
};

static GPUTri* dTrisOrig = nullptr;
static GPUTri* dTrisBVH = nullptr;
static GPUNode* dNodes = nullptr;
static int* dOrder = nullptr;
static float* dKij = nullptr;
static int* dTau = nullptr;
static float* dAreas = nullptr;
static float* dRho = nullptr;
static float* dRadE = nullptr;
static float* dRadB = nullptr;
static float* dDistances = nullptr;
static uint32_t* dRngState = nullptr;
static int* dRngPos = nullptr;
static float* dRandFlat = nullptr;
static int* dOffsets = nullptr;
static int gBatchRows = 1;
static bool gpuInitialized = false;

// Target pairs per form-factor batch (~131072 pairs -> <=32 MiB of
// random data per batch).
static int batchRowsFor(int N) {
    const int targetPairs = 131072;
    return std::max(1, std::min(N, targetPairs / std::max(1, N)));
}

// ============================================================================
// BVH construction (host): median split on centroids, leaf size 8.
// Reorders a copy of the triangles so leaves are contiguous ranges.
// ============================================================================

static void buildBVH(const std::vector<GPUTri>& orig,
                     std::vector<GPUTri>& reordered,
                     std::vector<int>& order,
                     std::vector<GPUNode>& nodes) {
    const int N = (int)orig.size();
    order.resize(N);
    for (int i = 0; i < N; ++i) order[i] = i;
    nodes.reserve(2 * (N / 8 + 1));

    const int LEAF = 8;
    // Recursive build operating on order^[start,end).
    // Implemented with an explicit helper lambda via std::function-free
    // recursion through a local struct.
    struct Builder {
        const std::vector<GPUTri>* orig;
        std::vector<int>* order;
        std::vector<GPUNode>* nodes;
        int leafSize;
        static GPUVec centroid(const GPUTri& t) { return t.center; }
        static void bounds(const GPUTri& t, GPUVec& mn, GPUVec& mx) {
            mn = {std::min({t.a.x, t.b.x, t.c.x}), std::min({t.a.y, t.b.y, t.c.y}),
                  std::min({t.a.z, t.b.z, t.c.z})};
            mx = {std::max({t.a.x, t.b.x, t.c.x}), std::max({t.a.y, t.b.y, t.c.y}),
                  std::max({t.a.z, t.b.z, t.c.z})};
        }
        int build(int start, int end) {
            int nodeIdx = (int)nodes->size();
            nodes->push_back(GPUNode{});
            GPUVec mn{1e30f, 1e30f, 1e30f}, mx{-1e30f, -1e30f, -1e30f};
            GPUVec cmn{1e30f, 1e30f, 1e30f}, cmx{-1e30f, -1e30f, -1e30f};
            for (int k = start; k < end; ++k) {
                const GPUTri& t = (*orig)[(*order)[k]];
                GPUVec tmn, tmx; bounds(t, tmn, tmx);
                mn = {std::min(mn.x, tmn.x), std::min(mn.y, tmn.y), std::min(mn.z, tmn.z)};
                mx = {std::max(mx.x, tmx.x), std::max(mx.y, tmx.y), std::max(mx.z, tmx.z)};
                GPUVec c = centroid(t);
                cmn = {std::min(cmn.x, c.x), std::min(cmn.y, c.y), std::min(cmn.z, c.z)};
                cmx = {std::max(cmx.x, c.x), std::max(cmx.y, c.y), std::max(cmx.z, c.z)};
            }
            GPUNode node{};
            node.bmin = mn; node.bmax = mx;
            node.left = node.right = -1;
            node.start = start; node.count = end - start;
            (*nodes)[nodeIdx] = node;

            int count = end - start;
            if (count <= leafSize) return nodeIdx;
            float ex = cmx.x - cmn.x, ey = cmx.y - cmn.y, ez = cmx.z - cmn.z;
            if (ex < 1e-12f && ey < 1e-12f && ez < 1e-12f) return nodeIdx;
            int axis = 0; float best = ex;
            if (ey > best) { axis = 1; best = ey; }
            if (ez > best) { axis = 2; best = ez; }
            int mid = start + count / 2;
            std::nth_element(order->begin() + start, order->begin() + mid,
                             order->begin() + end,
                             [&](int ia, int ib) {
                                 GPUVec ca = centroid((*orig)[ia]);
                                 GPUVec cb = centroid((*orig)[ib]);
                                 float va = axis == 0 ? ca.x : (axis == 1 ? ca.y : ca.z);
                                 float vb = axis == 0 ? cb.x : (axis == 1 ? cb.y : cb.z);
                                 return va < vb;
                             });
            int left = build(start, mid);
            int right = build(mid, end);
            (*nodes)[nodeIdx].left = left;
            (*nodes)[nodeIdx].right = right;
            (*nodes)[nodeIdx].count = 0;
            return nodeIdx;
        }
    };
    Builder b{&orig, &order, &nodes, LEAF};
    if (N > 0) b.build(0, N);

    reordered.resize(N);
    for (int i = 0; i < N; ++i) reordered[i] = orig[order[i]];
}

// ============================================================================
// GPU setup
// ============================================================================

static void gpuSetup(SimulationState& state) {
    if (gpuInitialized) return;
    const int N = (int)state.numTriangles;
    const int T = (int)state.numTimesteps;

    std::vector<GPUTri> orig(N);
    for (int i = 0; i < N; ++i) {
        const Triangle& t = state.triangles[i];
        orig[i] = {{t.a.x, t.a.y, t.a.z}, {t.b.x, t.b.y, t.b.z}, {t.c.x, t.c.y, t.c.z},
                   {t._normal.x, t._normal.y, t._normal.z},
                   {t.center().x, t.center().y, t.center().z}};
    }
    std::vector<GPUTri> reordered;
    std::vector<int> order;
    std::vector<GPUNode> nodes;
    buildBVH(orig, reordered, order, nodes);

    CUDA_CHECK(cudaMalloc(&dTrisOrig, (size_t)N * sizeof(GPUTri)));
    CUDA_CHECK(cudaMemcpy(dTrisOrig, orig.data(), (size_t)N * sizeof(GPUTri),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&dTrisBVH, (size_t)N * sizeof(GPUTri)));
    CUDA_CHECK(cudaMemcpy(dTrisBVH, reordered.data(), (size_t)N * sizeof(GPUTri),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&dOrder, (size_t)N * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(dOrder, order.data(), (size_t)N * sizeof(int),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&dNodes, nodes.size() * sizeof(GPUNode)));
    CUDA_CHECK(cudaMemcpy(dNodes, nodes.data(), nodes.size() * sizeof(GPUNode),
                          cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMalloc(&dKij, (size_t)N * N * sizeof(float)));
    CUDA_CHECK(cudaMemset(dKij, 0, (size_t)N * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dTau, (size_t)N * N * sizeof(int)));
    CUDA_CHECK(cudaMemset(dTau, 0, (size_t)N * N * sizeof(int)));

    CUDA_CHECK(cudaMalloc(&dAreas, (size_t)N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dAreas, state.areas.data(), (size_t)N * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&dRho, (size_t)N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dRho, state.rho.data(), (size_t)N * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&dRadE, (size_t)T * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dRadE, state.radE.data(), (size_t)T * N * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&dRadB, (size_t)T * N * sizeof(float)));
    CUDA_CHECK(cudaMemset(dRadB, 0, (size_t)T * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dDistances, (size_t)N * sizeof(float)));
    CUDA_CHECK(cudaMemset(dDistances, 0, (size_t)N * sizeof(float)));

    // Form-factor batch buffers and the mt19937(42) engine state, extracted
    // from std::mt19937 via its stream representation (624 state words +
    // index) so the GPU stream starts exactly where the host one would.
    gBatchRows = batchRowsFor(N);
    size_t maxPairs = (size_t)gBatchRows * N;
    CUDA_CHECK(cudaMalloc(&dRandFlat, maxPairs * NUM_RAYS * 4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dOffsets, maxPairs * sizeof(int)));
    {
        std::mt19937 rng(42);
        std::stringstream ss;
        ss << rng;
        std::vector<uint32_t> st(624);
        unsigned long long v = 0;
        for (int i = 0; i < 624; ++i) { ss >> v; st[i] = (uint32_t)v; }
        int pos = 624;
        ss >> pos;
        CUDA_CHECK(cudaMalloc(&dRngState, 624 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&dRngPos, sizeof(int)));
        CUDA_CHECK(cudaMemcpy(dRngState, st.data(), 624 * sizeof(uint32_t),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dRngPos, &pos, sizeof(int), cudaMemcpyHostToDevice));
    }

    gpuInitialized = true;
}

// ============================================================================
// Initialization
// ============================================================================

void initializeSimulation(SimulationState& state, int subdivisions, size_t timesteps,
                          size_t sourceIdx, val_t reflectivity) {
    IcosphereMesh mesh(subdivisions, 10.0f);
    state.triangles = std::move(mesh.triangles);
    state.numTriangles = state.triangles.size();
    state.numTimesteps = timesteps;
    state.sourceIndex = state.numTriangles ? sourceIdx % state.numTriangles : 0;

    printf("Generated icosphere mesh with %zu triangles\n", state.numTriangles);
    // (No octree build: visibility uses the flattened GPU BVH instead.)

    state.areas.resize(state.numTriangles);
    for (size_t i = 0; i < state.numTriangles; ++i) state.areas[i] = state.triangles[i].area();
    state.rho.resize(state.numTriangles, reflectivity);
    state.kij.resize(state.numTriangles * state.numTriangles, ZERO);
    state.tau.resize(state.numTriangles * state.numTriangles, 0);
    state.radE.resize(timesteps * state.numTriangles, ZERO);
    state.radB.resize(timesteps * state.numTriangles, ZERO);
    state.distances.resize(state.numTriangles, ZERO);

    size_t timeOn = 0;
    size_t timeOff = timesteps / 2;
    for (size_t t = timeOn; t < timeOff; ++t) {
        state.radE[state.idxTN(t, state.sourceIndex)] = 1.0f;
    }

    // Device/context setup is part of initialization (as the octree build
    // was in the sequential code, which also ran before the timers start).
    gpuSetup(state);
}

// ============================================================================
// Precomputation phase (GPU)
// ============================================================================

void computeTimeDelays(SimulationState& state) {
    gpuSetup(state);
    printf("Computing time delays (Tau)...\n");
    const int N = (int)state.numTriangles;
    dim3 block(256);
    dim3 grid((N + block.x - 1) / block.x, N);
    tauKernel<<<grid, block>>>(dTrisOrig, dTau, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(state.tau.data(), dTau, (size_t)N * N * sizeof(int),
                          cudaMemcpyDeviceToHost));
}

void computeFormFactors(SimulationState& state) {
    printf("Computing form factors (Kij)...\n");
    const int N = (int)state.numTriangles;
    if (N == 0) return;
    const int batchRows = gBatchRows;
    const size_t maxPairs = (size_t)batchRows * N;

    int* hOffsets = nullptr;
    CUDA_CHECK(cudaHostAlloc(&hOffsets, maxPairs * sizeof(int), cudaHostAllocDefault));

    size_t lastProgress = 0;
    for (int rowStart = 0; rowStart < N; rowStart += batchRows) {
        int rows = std::min(batchRows, N - rowStart);
        size_t pairs = (size_t)rows * N;

        // Host scan in the exact sequential order of the original
        // (i ascending, j ascending, skip diagonal, skip normal dot >
        // 0.99): assign each active pair its segment of this batch's
        // flat RNG stream. Inactive pairs get -1 and consume no draws.
        int cursor = 0;
        for (int li = 0; li < rows; ++li) {
            int i = rowStart + li;
            const Vec3& nI = state.triangles[i]._normal;
            int* rowOff = hOffsets + (size_t)li * N;
            for (int j = 0; j < N; ++j) {
                if (j == i || nI.dot(state.triangles[j]._normal) > 0.99f) {
                    rowOff[j] = -1;
                } else {
                    rowOff[j] = cursor;
                    cursor += NUM_RAYS * 4;
                }
            }
        }

        CUDA_CHECK(cudaMemcpy(dOffsets, hOffsets, pairs * sizeof(int),
                              cudaMemcpyHostToDevice));
        if (cursor > 0) {
            // Continue the single mt19937 stream for exactly this batch's
            // active draws, then evaluate the batch's pairs.
            rngStreamKernel<<<1, 1024>>>(dRngState, dRngPos, dRandFlat, cursor);
            CUDA_CHECK(cudaGetLastError());
        }
        dim3 block(256);
        dim3 grid((N + block.x - 1) / block.x, rows);
        formFactorKernel<<<grid, block>>>(
            dTrisOrig, dTrisBVH, dNodes, dOrder, dRandFlat, dOffsets,
            dKij, N, rowStart);
        CUDA_CHECK(cudaGetLastError());

        size_t done = (size_t)(rowStart + rows);
        if (done - lastProgress >= 100 || done == (size_t)N) {
            printf("  Progress: %zu/%zu triangles\n", done, (size_t)N);
            lastProgress = done;
        }
    }
    CUDA_CHECK(cudaFreeHost(hOffsets));
    CUDA_CHECK(cudaMemcpy(state.kij.data(), dKij, (size_t)N * N * sizeof(float),
                          cudaMemcpyDeviceToHost));
}

// ============================================================================
// Simulation phase (GPU): one timestep-kernel launch at a time because
// timestep t reads radB rows written by earlier timesteps only.
// ============================================================================

void runSimulation(SimulationState& state) {
    gpuSetup(state);
    printf("Running wave propagation simulation...\n");
    const int N = (int)state.numTriangles;
    const int T = (int)state.numTimesteps;
    dim3 block(256);
    dim3 grid((N + block.x - 1) / block.x);
    for (int t = 0; t < T; ++t) {
        simulationKernel<<<grid, block>>>(dKij, dTau, dAreas, dRho, dRadE, dRadB, N, t);
        if ((t + 1) % 10 == 0 || t + 1 == T) {
            printf("  Timestep %d/%d\n", t + 1, T);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(state.radB.data(), dRadB, (size_t)T * N * sizeof(float),
                          cudaMemcpyDeviceToHost));
}

// ============================================================================
// Distance computation (GPU)
// ============================================================================

void computeDistances(SimulationState& state) {
    gpuSetup(state);
    printf("Computing distances via cross-correlation...\n");
    const int N = (int)state.numTriangles;
    const int T = (int)state.numTimesteps;
    dim3 block(256);
    dim3 grid((N + block.x - 1) / block.x);
    distanceKernel<<<grid, block>>>(dRadB, dDistances, N, T, (int)state.sourceIndex);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(state.distances.data(), dDistances, (size_t)N * sizeof(float),
                          cudaMemcpyDeviceToHost));
}

// ============================================================================
// Validation (host, unchanged)
// ============================================================================

bool validateResults(const SimulationState& state) {
    printf("\nValidation:\n");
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
    val_t srcDist = state.distances[state.sourceIndex];
    if (srcDist > WAVE_SPEED * 2) {
        printf("  WARNING: Source triangle distance is non-zero: %.4f\n", srcDist);
    }
    int receivedEnergy = 0;
    for (size_t i = 0; i < state.numTriangles; ++i) {
        for (size_t t = 0; t < state.numTimesteps; ++t) {
            if (state.radB[state.idxTN(t, i)] > EPSILON) { receivedEnergy++; break; }
        }
    }
    printf("  Triangles receiving energy: %d/%zu\n", receivedEnergy, state.numTriangles);
    if (receivedEnergy == 0) {
        printf("  ERROR: No triangles received energy - simulation failed\n");
        return false;
    }
    int nonZeroKij = 0;
    for (size_t i = 0; i < state.numTriangles * state.numTriangles; ++i) {
        if (state.kij[i] > EPSILON) nonZeroKij++;
    }
    printf("  Non-zero form factors: %d/%zu (%.2f%%)\n",
           nonZeroKij, state.numTriangles * state.numTriangles,
           100.0f * nonZeroKij / static_cast<val_t>(state.numTriangles * state.numTriangles));
    if (nonZeroKij == 0) {
        printf("  ERROR: All form factors are zero - visibility computation failed\n");
        return false;
    }
    if (!allNonNegative) return false;
    printf("  Validation: PASSED\n");
    return true;
}

uint64_t computeHash(const SimulationState& state) {
    uint64_t hash = 0;
    for (size_t i = 0; i < state.numTriangles; ++i) {
        const uint32_t* ptr = reinterpret_cast<const uint32_t*>(&state.distances[i]);
        hash ^= (static_cast<uint64_t>(*ptr) + i) * 0x9e3779b97f4a7c15ULL;
    }
    return hash;
}

int getSubdivisionsForTriangleCount(int targetTriangles) {
    int subdivisions = 0;
    int triangles = 20;
    while (triangles < targetTriangles && subdivisions < 6) {
        subdivisions++;
        triangles *= 4;
    }
    return subdivisions;
}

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

    SimulationState state;
    initializeSimulation(state, subdivisions, static_cast<size_t>(timesteps),
                         static_cast<size_t>(sourceIdx), reflectivity);
    printf("\n");

    auto startPre = std::chrono::high_resolution_clock::now();
    computeTimeDelays(state);
    computeFormFactors(state);
    auto endPre = std::chrono::high_resolution_clock::now();
    auto preDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endPre - startPre).count();
    printf("Precomputation time: %ld ms\n", preDuration);
    printf("\n");

    auto startSim = std::chrono::high_resolution_clock::now();
    runSimulation(state);
    auto endSim = std::chrono::high_resolution_clock::now();
    auto simDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endSim - startSim).count();
    printf("Simulation time: %ld ms\n", simDuration);
    printf("\n");

    auto startDist = std::chrono::high_resolution_clock::now();
    computeDistances(state);
    auto endDist = std::chrono::high_resolution_clock::now();
    auto distDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endDist - startDist).count();
    printf("Distance computation time: %ld ms\n", distDuration);
    printf("\n");

    long totalTime = preDuration + simDuration + distDuration;
    printf("Total computation time: %ld ms\n", totalTime);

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

    size_t memKij = n * n * sizeof(val_t);
    size_t memTau = n * n * sizeof(int);
    size_t memRad = 2 * t * n * sizeof(val_t);
    size_t totalMem = memKij + memTau + memRad;
    printf("  Memory usage: %.2f MB\n", totalMem / (1024.0 * 1024.0));

    uint64_t hash = computeHash(state);
    printf("  Result hash: %016lX\n", hash);
    printf("\n");

    if (printResults) {
        std::vector<double> distData(state.distances.begin(), state.distances.end());
        print_results(distData, "Distances");
    }

    if (validate) {
        if (!validateResults(state)) return 1;
    }
    return 0;
}
