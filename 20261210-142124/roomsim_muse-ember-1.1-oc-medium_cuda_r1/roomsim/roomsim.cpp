/**
 * Room Response Simulation Benchmark (CUDA)
 *
 * GPU-parallel version of the sequential radiosity room-response simulation:
 *  1. Form factors (Kij) between all triangle pairs (Monte-Carlo rays,
 *     octree-accelerated visibility)        -> one CUDA thread per pair
 *  2. Time delays (Tau)                     -> one CUDA thread per pair
 *  3. Wave propagation over timesteps       -> one thread block per receiver
 *                                               triangle per timestep
 *  4. Distance estimation by cross-correlation -> one CUDA thread per triangle
 *
 * Compiled by nvcc as a CUDA source file (see CMakeLists.txt).  Host code
 * (mesh generation, octree construction) is unchanged in semantics; all
 * hot phases run unconditionally on the GPU.  The sequential mt19937 sample
 * stream is replaced by a per-pair PCG32 stream seeded deterministically
 * from the pair index (statistically equivalent Monte-Carlo sampling).
 */

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <vector>

#include <cuda_runtime.h>

#include "../common/results_output.hpp"

// ============================================================================
// Types and constants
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

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t err_ = (expr);                                             \
        if (err_ != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr,       \
                         __FILE__, __LINE__, cudaGetErrorString(err_));        \
            std::abort();                                                      \
        }                                                                      \
    } while (0)

// ============================================================================
// Host vector / triangle types (unchanged semantics)
// ============================================================================

struct Vec3 {
    val_t x, y, z;
    constexpr Vec3() : x(0), y(0), z(0) {}
    constexpr Vec3(val_t x, val_t y, val_t z) : x(x), y(y), z(z) {}
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(val_t s) const { return {x * s, y * s, z * s}; }
    Vec3 operator/(val_t s) const { return {x / s, y / s, z / s}; }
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
        Vec3 ab = b - a, ac = c - a;
        return 0.5f * ab.cross(ac).norm();
    }
};

// ============================================================================
// Octree for spatial acceleration (host construction, unchanged)
// ============================================================================

bool triangleBoxOverlap(const Vec3& boxCenter, const Vec3& boxHalfSize, const Triangle& tri) {
    Vec3 v0 = tri.a - boxCenter, v1 = tri.b - boxCenter, v2 = tri.c - boxCenter;
    Vec3 e0 = v1 - v0, e1 = v2 - v1, e2 = v0 - v2;
    auto minMax3 = [](val_t a, val_t b, val_t c) {
        return std::make_pair(std::min({a, b, c}), std::max({a, b, c}));
    };
    auto [minX, maxX] = minMax3(v0.x, v1.x, v2.x);
    if (minX > boxHalfSize.x || maxX < -boxHalfSize.x) return false;
    auto [minY, maxY] = minMax3(v0.y, v1.y, v2.y);
    if (minY > boxHalfSize.y || maxY < -boxHalfSize.y) return false;
    auto [minZ, maxZ] = minMax3(v0.z, v1.z, v2.z);
    if (minZ > boxHalfSize.z || maxZ < -boxHalfSize.z) return false;
    Vec3 triNormal = e0.cross(e1);
    val_t d = triNormal.dot(v0);
    val_t r = boxHalfSize.x * std::abs(triNormal.x) + boxHalfSize.y * std::abs(triNormal.y) +
              boxHalfSize.z * std::abs(triNormal.z);
    if (std::abs(d) > r) return false;
    auto testAxis = [&](const Vec3& axis) {
        val_t p0 = axis.dot(v0), p1 = axis.dot(v1), p2 = axis.dot(v2);
        val_t rr = boxHalfSize.x * std::abs(axis.x) + boxHalfSize.y * std::abs(axis.y) +
                   boxHalfSize.z * std::abs(axis.z);
        auto [minP, maxP] = minMax3(p0, p1, p2);
        return !(minP > rr || maxP < -rr);
    };
    Vec3 axes[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    Vec3 edges[3] = {e0, e1, e2};
    for (const auto& axis : axes)
        for (const auto& edge : edges) {
            Vec3 crossAxis = axis.cross(edge);
            if (crossAxis.squaredNorm() > EPSILON && !testAxis(crossAxis)) return false;
        }
    return true;
}

constexpr size_t MAX_OCTREE_TRIS = 8;
constexpr val_t MAX_OCTREE_LEAF_SIZE = 0.5f;

class Octree {
public:
    Vec3 minBound, maxBound, halfExtent, center;
    std::unique_ptr<Octree> children[8];
    std::vector<size_t> triangleIndices;
    const std::vector<Triangle>* allTriangles = nullptr;

    void build(const std::vector<Triangle>& triangles) {
        allTriangles = &triangles;
        if (triangles.empty()) return;
        minBound = triangles[0].a;
        maxBound = triangles[0].a;
        for (const auto& tri : triangles)
            for (const auto* v : {&tri.a, &tri.b, &tri.c}) {
                minBound.x = std::min(minBound.x, v->x);
                minBound.y = std::min(minBound.y, v->y);
                minBound.z = std::min(minBound.z, v->z);
                maxBound.x = std::max(maxBound.x, v->x);
                maxBound.y = std::max(maxBound.y, v->y);
                maxBound.z = std::max(maxBound.z, v->z);
            }
        std::vector<size_t> allIndices(triangles.size());
        for (size_t i = 0; i < triangles.size(); ++i) allIndices[i] = i;
        buildNode(allIndices, minBound, maxBound);
    }

private:
    void buildNode(const std::vector<size_t>& indices, const Vec3& nodeMin, const Vec3& nodeMax) {
        minBound = nodeMin;
        maxBound = nodeMax;
        halfExtent = (maxBound - minBound) * 0.5f;
        center = (minBound + maxBound) * 0.5f;
        if (indices.size() <= MAX_OCTREE_TRIS || (maxBound - minBound).norm() < MAX_OCTREE_LEAF_SIZE) {
            triangleIndices = indices;
            return;
        }
        Vec3 childHalfSize = halfExtent * 0.5f;
        std::vector<size_t> childIndices[8];
        for (size_t idx : indices) {
            const Triangle& tri = (*allTriangles)[idx];
            for (int i = 0; i < 8; ++i) {
                Vec3 childCenter = center;
                childCenter.x += (i & 1) ? childHalfSize.x : -childHalfSize.x;
                childCenter.y += (i & 2) ? childHalfSize.y : -childHalfSize.y;
                childCenter.z += (i & 4) ? childHalfSize.z : -childHalfSize.z;
                if (triangleBoxOverlap(childCenter, childHalfSize, tri))
                    childIndices[i].push_back(idx);
            }
        }
        bool canSplit = false;
        for (int i = 0; i < 8; ++i)
            if (!childIndices[i].empty() && childIndices[i].size() < indices.size()) { canSplit = true; break; }
        if (!canSplit) { triangleIndices = indices; return; }
        for (int i = 0; i < 8; ++i) {
            if (!childIndices[i].empty()) {
                Vec3 childMin = center, childMax = center;
                childMin.x = (i & 1) ? center.x : minBound.x;
                childMax.x = (i & 1) ? maxBound.x : center.x;
                childMin.y = (i & 2) ? center.y : minBound.y;
                childMax.y = (i & 2) ? maxBound.y : center.y;
                childMin.z = (i & 4) ? center.z : minBound.z;
                childMax.z = (i & 4) ? maxBound.z : center.z;
                children[i] = std::make_unique<Octree>();
                children[i]->allTriangles = allTriangles;
                children[i]->buildNode(childIndices[i], childMin, childMax);
            }
        }
    }
};

// ============================================================================
// Mesh generation: icosphere (unchanged)
// ============================================================================

class IcosphereMesh {
public:
    std::vector<Triangle> triangles;
    IcosphereMesh(int subdivisions, val_t radius) {
        const val_t t = (1.0f + std::sqrt(5.0f)) / 2.0f;
        std::vector<Vec3> vertices = {
            Vec3(-1,  t,  0).normalized() * radius, Vec3( 1,  t,  0).normalized() * radius,
            Vec3(-1, -t,  0).normalized() * radius, Vec3( 1, -t,  0).normalized() * radius,
            Vec3( 0, -1,  t).normalized() * radius, Vec3( 0,  1,  t).normalized() * radius,
            Vec3( 0, -1, -t).normalized() * radius, Vec3( 0,  1, -t).normalized() * radius,
            Vec3( t,  0, -1).normalized() * radius, Vec3( t,  0,  1).normalized() * radius,
            Vec3(-t,  0, -1).normalized() * radius, Vec3(-t,  0,  1).normalized() * radius};
        std::vector<std::array<idx_t, 3>> faces = {
            {0,11,5},{0,5,1},{0,1,7},{0,7,10},{0,10,11},{1,5,9},{5,11,4},{11,10,2},
            {10,7,6},{7,1,8},{3,9,4},{3,4,2},{3,2,6},{3,6,8},{3,8,9},{4,9,5},
            {2,4,11},{6,2,10},{8,6,7},{9,8,1}};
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
        for (const auto& face : faces)
            triangles.emplace_back(vertices[face[2]], vertices[face[1]], vertices[face[0]]);
    }
};

// ============================================================================
// Device data layout
// ============================================================================

// 12 floats: a(3) b(3) c(3) normal(3)
struct DevTri { float v[12]; };

// Flattened octree node (64 bytes)
struct GpuNode {
    float cx, cy, cz;
    float hx, hy, hz;
    int children[8];
    int triOffset;
    int triCount;
};

// ============================================================================
// Device helpers + kernels
// ============================================================================

__device__ __forceinline__ float devRayTriangle(
    float ox, float oy, float oz, float dx, float dy, float dz,
    const DevTri& tri) {
    float e1x = tri.v[3] - tri.v[0], e1y = tri.v[4] - tri.v[1], e1z = tri.v[5] - tri.v[2];
    float e2x = tri.v[6] - tri.v[0], e2y = tri.v[7] - tri.v[1], e2z = tri.v[8] - tri.v[2];
    float pvx = dy * e2z - dz * e2y, pvy = dz * e2x - dx * e2z, pvz = dx * e2y - dy * e2x;
    float det = e1x * pvx + e1y * pvy + e1z * pvz;
    constexpr float FLT_MAX_D = 3.402823466e38f;
    if (fabsf(det) < EPSILON) return FLT_MAX_D;
    float invDet = 1.0f / det;
    float tvx = ox - tri.v[0], tvy = oy - tri.v[1], tvz = oz - tri.v[2];
    float u = (tvx * pvx + tvy * pvy + tvz * pvz) * invDet;
    if (u < 0.0f || u > 1.0f) return FLT_MAX_D;
    float qvx = tvy * e1z - tvz * e1y, qvy = tvz * e1x - tvx * e1z, qvz = tvx * e1y - tvy * e1x;
    float v = (dx * qvx + dy * qvy + dz * qvz) * invDet;
    if (v < 0.0f || u + v > 1.0f) return FLT_MAX_D;
    return (e2x * qvx + e2y * qvy + e2z * qvz) * invDet;
}

__device__ __forceinline__ bool devRayIntersectsBox(
    float p1x, float p1y, float p1z, float p2x, float p2y, float p2z,
    const GpuNode& nd) {
    float dx = (p2x - p1x) * 0.5f, dy = (p2y - p1y) * 0.5f, dz = (p2z - p1z) * 0.5f;
    float cx = p1x + dx - nd.cx, cy = p1y + dy - nd.cy, cz = p1z + dz - nd.cz;
    float adx = fabsf(dx), ady = fabsf(dy), adz = fabsf(dz);
    if (fabsf(cx) > nd.hx + adx) return false;
    if (fabsf(cy) > nd.hy + ady) return false;
    if (fabsf(cz) > nd.hz + adz) return false;
    if (fabsf(dy * cz - dz * cy) > nd.hy * adz + nd.hz * ady + EPSILON) return false;
    if (fabsf(dz * cx - dx * cz) > nd.hz * adx + nd.hx * adz + EPSILON) return false;
    if (fabsf(dx * cy - dy * cx) > nd.hx * ady + nd.hy * adx + EPSILON) return false;
    return true;
}

__device__ __forceinline__ bool devIsRayBlocked(
    float fx, float fy, float fz, float tx, float ty, float tz,
    const DevTri* __restrict__ tris, const GpuNode* __restrict__ nodes,
    const int* __restrict__ triIndices, int root, int srcIdx, int dstIdx) {
    float dx = tx - fx, dy = ty - fy, dz = tz - fz;
    float rayLen = sqrtf(dx * dx + dy * dy + dz * dz);
    if (rayLen < EPSILON) return true;
    float inv = 1.0f / rayLen;
    float ndx = dx * inv, ndy = dy * inv, ndz = dz * inv;

    int stack[256];
    int sp = 0;
    if (devRayIntersectsBox(fx, fy, fz, tx, ty, tz, nodes[root])) stack[sp++] = root;
    while (sp > 0) {
        const GpuNode& nd = nodes[stack[--sp]];
        if (nd.triCount > 0) {
            for (int k = 0; k < nd.triCount; ++k) {
                int idx = triIndices[nd.triOffset + k];
                if (idx == srcIdx || idx == dstIdx) continue;
                float dist = devRayTriangle(fx, fy, fz, ndx, ndy, ndz, tris[idx]);
                if (dist > EPSILON && dist < rayLen - EPSILON) return true;
            }
        } else {
            for (int c = 7; c >= 0; --c) {
                int ch = nd.children[c];
                if (ch >= 0 && devRayIntersectsBox(fx, fy, fz, tx, ty, tz, nodes[ch]))
                    stack[sp++] = ch;
            }
        }
    }
    return false;
}

// PCG32 per-pair RNG (deterministic in the pair index)
__device__ __forceinline__ uint64_t splitmix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
__device__ __forceinline__ uint32_t pcgNext(uint64_t& state) {
    uint64_t old = state;
    state = old * 6364136223846793005ULL + 1442695040888963407ULL;
    uint32_t xorshifted = static_cast<uint32_t>(((old >> 18u) ^ old) >> 27u);
    uint32_t rot = static_cast<uint32_t>(old >> 59u);
    return (xorshifted >> rot) | (xorshifted << ((-static_cast<int32_t>(rot)) & 31));
}
__device__ __forceinline__ float pcgUniform(uint64_t& state) {
    return static_cast<float>(pcgNext(state) >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ void devRandomPoint(const DevTri& t, uint64_t& rng,
                                               float& px, float& py, float& pz) {
    float u = pcgUniform(rng), v = pcgUniform(rng);
    if (u + v > 1.0f) { u = 1.0f - u; v = 1.0f - v; }
    float abx = t.v[3] - t.v[0], aby = t.v[4] - t.v[1], abz = t.v[5] - t.v[2];
    float acx = t.v[6] - t.v[0], acy = t.v[7] - t.v[1], acz = t.v[8] - t.v[2];
    px = t.v[0] + abx * u + acx * v;
    py = t.v[1] + aby * u + acy * v;
    pz = t.v[2] + abz * u + acz * v;
}

// One thread per (i,j) pair: exact form-factor / visibility semantics as the
// sequential computeKij, with per-pair PCG sampling.
__global__ __launch_bounds__(256) void formFactorKernel(
    const DevTri* __restrict__ tris, const GpuNode* __restrict__ nodes,
    const int* __restrict__ triIndices, int root, int N, float* __restrict__ kij) {
    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    long long total = static_cast<long long>(N) * N;
    if (idx >= total) return;
    int i = static_cast<int>(idx / N);
    int j = static_cast<int>(idx % N);
    long long out = idx;
    if (i == j) { kij[out] = ZERO; return; }

    DevTri triI = tris[i], triJ = tris[j];
    if (triI.v[9] * triJ.v[9] + triI.v[10] * triJ.v[10] + triI.v[11] * triJ.v[11] > 0.99f) {
        kij[out] = ZERO;
        return;
    }
    uint64_t rng = splitmix64(static_cast<uint64_t>(idx) + 0x9e3779b97f4a7c15ULL + 42ULL) | 1ULL;

    float sum = ZERO;
    constexpr float kPi = 3.14159265358979323846f;
    for (int r = 0; r < NUM_RAYS; ++r) {
        float pix, piy, piz, pjx, pjy, pjz;
        devRandomPoint(triI, rng, pix, piy, piz);
        devRandomPoint(triJ, rng, pjx, pjy, pjz);
        if (devIsRayBlocked(pix, piy, piz, pjx, pjy, pjz, tris, nodes, triIndices, root, i, j))
            continue;
        float vx = pjx - pix, vy = pjy - piy, vz = pjz - piz;
        float distSqr = vx * vx + vy * vy + vz * vz;
        if (distSqr < EPSILON) continue;
        float vNorm = sqrtf(distSqr);
        float cosI = (vx * triI.v[9] + vy * triI.v[10] + vz * triI.v[11]) / vNorm;
        cosI = fmaxf(cosI, ZERO);
        float cosJ = (-vx * triJ.v[9] - vy * triJ.v[10] - vz * triJ.v[11]) / vNorm;
        cosJ = fmaxf(cosJ, ZERO);
        if (cosI <= ZERO || cosJ <= ZERO) continue;
        sum += (cosI * cosJ) / (kPi * distSqr);
    }
    kij[out] = sum * INV_NUM_RAYS;
}

__global__ __launch_bounds__(256) void tauKernel(const float* __restrict__ centers,
                                                 int N, int* __restrict__ tau) {
    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N) * N) return;
    int i = static_cast<int>(idx / N), j = static_cast<int>(idx % N);
    if (i == j) { tau[idx] = 0; return; }
    float dx = centers[3 * i] - centers[3 * j];
    float dy = centers[3 * i + 1] - centers[3 * j + 1];
    float dz = centers[3 * i + 2] - centers[3 * j + 2];
    float dist = sqrtf(dx * dx + dy * dy + dz * dz);
    tau[idx] = static_cast<int>(ceilf(dist * INV_WAVE_SPEED));
}

// W[idx] = min(kij * area_j, 1): hoists the per-timestep min/multiply.
__global__ __launch_bounds__(256) void weightedKijKernel(const float* __restrict__ kij,
                                                         const float* __restrict__ areas,
                                                         int N, float* __restrict__ W) {
    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N) * N) return;
    int j = static_cast<int>(idx % N);
    float w = kij[idx] * areas[j];
    W[idx] = fminf(w, ONE);
}

// One block per receiver i for timestep t; coalesced row scan + block reduce.
__global__ __launch_bounds__(256) void simStepKernel(
    const float* __restrict__ W, const int* __restrict__ tau,
    const float* __restrict__ rho, float* __restrict__ radB,
    int N, int t, int sourceIndex, int timeOff) {
    int i = blockIdx.x;
    if (i >= N) return;
    float sumB = ZERO;
    const float* wRow = W + static_cast<long long>(i) * N;
    const int* tauRow = tau + static_cast<long long>(i) * N;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        if (j == i) continue;
        int tauij = tauRow[j];
        if (t < tauij) continue;
        float w = wRow[j];
        if (w <= ZERO) continue;
        float radJ = radB[static_cast<long long>(t - tauij) * N + j];
        if (radJ <= ZERO) continue;
        sumB += w * radJ;
    }
    // Block reduction (warp shuffle + shared memory)
    __shared__ float warpSums[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) sumB += __shfl_down_sync(0xffffffffu, sumB, off);
    if (lane == 0) warpSums[warp] = sumB;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = ZERO;
        int nWarps = (blockDim.x + 31) >> 5;
        for (int k = 0; k < nWarps; ++k) total += warpSums[k];
        val_t emission = (i == sourceIndex && t < timeOff) ? 1.0f : ZERO;
        radB[static_cast<long long>(t) * N + i] = rho[i] * total + emission;
    }
}

__global__ __launch_bounds__(256) void transposeKernel(const float* __restrict__ in,
                                                       float* __restrict__ out, int T, int N) {
    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(T) * N) return;
    int t = static_cast<int>(idx / N), n = static_cast<int>(idx % N);
    out[static_cast<long long>(n) * T + t] = in[idx];
}

__global__ __launch_bounds__(256) void distanceKernel(const float* __restrict__ radBT,
                                                      float* __restrict__ distances,
                                                      int N, int T, int sourceIndex) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float* rowI = radBT + static_cast<long long>(i) * T;
    const float* rowS = radBT + static_cast<long long>(sourceIndex) * T;
    float maxCorr = ZERO;
    int bestT = 0;
    for (int t = 0; t < T; ++t) {
        float sum = ZERO;
        for (int tt = t; tt < T; ++tt) sum += rowS[tt - t] * rowI[tt];
        if (sum > maxCorr) { maxCorr = sum; bestT = t; }
    }
    distances[i] = WAVE_SPEED * static_cast<float>(bestT);
}

// ============================================================================
// Simulation state (host mirrors for validation / output)
// ============================================================================

struct SimulationState {
    size_t numTriangles = 0;
    size_t numTimesteps = 0;
    std::vector<Triangle> triangles;
    std::vector<val_t> areas, rho, kij, radE, radB, distances;
    std::vector<int> tau;
    Octree octree;
    size_t sourceIndex = 0;
    size_t idx2d(size_t i, size_t j) const { return i * numTriangles + j; }
    size_t idxTN(size_t t, size_t n) const { return t * numTriangles + n; }
};

// ============================================================================
// Device buffers (allocated once, reused across phases)
// ============================================================================

static DevTri* d_tris = nullptr;
static float* d_centers = nullptr;
static GpuNode* d_nodes = nullptr;
static int* d_triIndices = nullptr;
static int d_root = -1;
static float *d_areas = nullptr, *d_rho = nullptr, *d_kij = nullptr, *d_W = nullptr;
static int* d_tau = nullptr;
static float *d_radB = nullptr, *d_radBT = nullptr, *d_distances = nullptr;
static bool deviceReady = false;

static int flattenOctreeRec(const Octree& node, std::vector<GpuNode>& nodes,
                            std::vector<int>& flatIdx) {
    int myIdx = static_cast<int>(nodes.size());
    nodes.push_back(GpuNode());
    GpuNode nd{};
    nd.cx = node.center.x; nd.cy = node.center.y; nd.cz = node.center.z;
    nd.hx = node.halfExtent.x; nd.hy = node.halfExtent.y; nd.hz = node.halfExtent.z;
    for (int c = 0; c < 8; ++c) nd.children[c] = -1;
    nd.triOffset = -1;
    nd.triCount = 0;
    if (!node.triangleIndices.empty()) {
        nd.triOffset = static_cast<int>(flatIdx.size());
        nd.triCount = static_cast<int>(node.triangleIndices.size());
        for (size_t id : node.triangleIndices) flatIdx.push_back(static_cast<int>(id));
    }
    nodes[myIdx] = nd;
    for (int c = 0; c < 8; ++c)
        if (node.children[c]) {
            int childIdx = flattenOctreeRec(*node.children[c], nodes, flatIdx);
            nodes[myIdx].children[c] = childIdx;
        }
    return myIdx;
}

static void ensureDeviceBuffers(const SimulationState& state) {
    if (deviceReady) return;
    const size_t N = state.numTriangles;
    const size_t T = state.numTimesteps;

    std::vector<DevTri> devTris(N);
    std::vector<float> centers(3 * N);
    for (size_t i = 0; i < N; ++i) {
        const Triangle& tr = state.triangles[i];
        devTris[i].v[0] = tr.a.x; devTris[i].v[1] = tr.a.y; devTris[i].v[2] = tr.a.z;
        devTris[i].v[3] = tr.b.x; devTris[i].v[4] = tr.b.y; devTris[i].v[5] = tr.b.z;
        devTris[i].v[6] = tr.c.x; devTris[i].v[7] = tr.c.y; devTris[i].v[8] = tr.c.z;
        Vec3 nm = tr.normal();
        devTris[i].v[9] = nm.x; devTris[i].v[10] = nm.y; devTris[i].v[11] = nm.z;
        Vec3 c = tr.center();
        centers[3 * i] = c.x; centers[3 * i + 1] = c.y; centers[3 * i + 2] = c.z;
    }

    std::vector<GpuNode> nodes;
    std::vector<int> flatIdx;
    nodes.reserve(4096);
    d_root = flattenOctreeRec(state.octree, nodes, flatIdx);

    auto allocCopy = [](void** dst, size_t bytes, const void* src) {
        CUDA_CHECK(cudaMalloc(dst, bytes));
        CUDA_CHECK(cudaMemcpy(*dst, src, bytes, cudaMemcpyHostToDevice));
    };
    allocCopy(reinterpret_cast<void**>(&d_tris), N * sizeof(DevTri), devTris.data());
    allocCopy(reinterpret_cast<void**>(&d_centers), 3 * N * sizeof(float), centers.data());
    allocCopy(reinterpret_cast<void**>(&d_nodes), nodes.size() * sizeof(GpuNode), nodes.data());
    allocCopy(reinterpret_cast<void**>(&d_triIndices),
              std::max<size_t>(flatIdx.size(), 1) * sizeof(int), flatIdx.data());
    allocCopy(reinterpret_cast<void**>(&d_areas), N * sizeof(float), state.areas.data());
    allocCopy(reinterpret_cast<void**>(&d_rho), N * sizeof(float), state.rho.data());

    CUDA_CHECK(cudaMalloc(&d_kij, N * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W, N * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tau, N * N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_radB, T * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_radBT, T * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_distances, N * sizeof(float)));
    deviceReady = true;
}

// ============================================================================
// Initialization (host mesh/octree as before, then upload to GPU)
// ============================================================================

void initializeSimulation(SimulationState& state, int subdivisions, size_t timesteps,
                          size_t sourceIdx, val_t reflectivity) {
    IcosphereMesh mesh(subdivisions, 10.0f);
    state.triangles = std::move(mesh.triangles);
    state.numTriangles = state.triangles.size();
    state.numTimesteps = timesteps;
    state.sourceIndex = sourceIdx % state.numTriangles;

    printf("Generated icosphere mesh with %zu triangles\n", state.numTriangles);
    printf("Building octree...\n");
    state.octree.build(state.triangles);

    state.areas.resize(state.numTriangles);
    for (size_t i = 0; i < state.numTriangles; ++i) state.areas[i] = state.triangles[i].area();
    state.rho.resize(state.numTriangles, reflectivity);
    state.kij.resize(state.numTriangles * state.numTriangles, ZERO);
    state.tau.resize(state.numTriangles * state.numTriangles, 0);
    state.radE.resize(timesteps * state.numTriangles, ZERO);
    state.radB.resize(timesteps * state.numTriangles, ZERO);
    state.distances.resize(state.numTriangles, ZERO);

    size_t timeOff = timesteps / 2;  // source active for first half (see sim kernel)
    for (size_t t = 0; t < timeOff; ++t)
        state.radE[state.idxTN(t, state.sourceIndex)] = 1.0f;

    ensureDeviceBuffers(state);
}

// ============================================================================
// GPU phases
// ============================================================================

void computeTimeDelays(SimulationState& state) {
    printf("Computing time delays (Tau)...\n");
    int N = static_cast<int>(state.numTriangles);
    long long total = static_cast<long long>(N) * N;
    int blocks = static_cast<int>((total + 255) / 256);
    tauKernel<<<blocks, 256>>>(d_centers, N, d_tau);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

void computeFormFactors(SimulationState& state) {
    printf("Computing form factors (Kij)...\n");
    int N = static_cast<int>(state.numTriangles);
    long long total = static_cast<long long>(N) * N;
    int blocks = static_cast<int>((total + 255) / 256);
    formFactorKernel<<<blocks, 256>>>(d_tris, d_nodes, d_triIndices, d_root, N, d_kij);
    CUDA_CHECK(cudaGetLastError());
    // Precompute min(kij*area_j, 1) once for all timesteps.
    weightedKijKernel<<<blocks, 256>>>(d_kij, d_areas, N, d_W);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

void runSimulation(SimulationState& state) {
    printf("Running wave propagation simulation...\n");
    int N = static_cast<int>(state.numTriangles);
    int T = static_cast<int>(state.numTimesteps);
    int timeOff = T / 2;
    for (int t = 0; t < T; ++t) {
        simStepKernel<<<N, 256>>>(d_W, d_tau, d_rho, d_radB, N, t,
                                  static_cast<int>(state.sourceIndex), timeOff);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());
}

void computeDistances(SimulationState& state) {
    printf("Computing distances via cross-correlation...\n");
    int N = static_cast<int>(state.numTriangles);
    int T = static_cast<int>(state.numTimesteps);
    long long tn = static_cast<long long>(T) * N;
    transposeKernel<<<static_cast<int>((tn + 255) / 256), 256>>>(d_radB, d_radBT, T, N);
    distanceKernel<<<static_cast<int>((N + 255) / 256), 256>>>(
        d_radBT, d_distances, N, T, static_cast<int>(state.sourceIndex));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Copy results back for host validation / output.
    CUDA_CHECK(cudaMemcpy(state.kij.data(), d_kij, (size_t)N * N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(state.tau.data(), d_tau, (size_t)N * N * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(state.radB.data(), d_radB, (size_t)T * N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(state.distances.data(), d_distances, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost));
}

// ============================================================================
// Validation / hash (unchanged)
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
    if (srcDist > WAVE_SPEED * 2)
        printf("  WARNING: Source triangle distance is non-zero: %.4f\n", srcDist);
    int receivedEnergy = 0;
    for (size_t i = 0; i < state.numTriangles; ++i)
        for (size_t t = 0; t < state.numTimesteps; ++t)
            if (state.radB[state.idxTN(t, i)] > EPSILON) { receivedEnergy++; break; }
    printf("  Triangles receiving energy: %d/%zu\n", receivedEnergy, state.numTriangles);
    if (receivedEnergy == 0) {
        printf("  ERROR: No triangles received energy - simulation failed\n");
        return false;
    }
    int nonZeroKij = 0;
    for (size_t i = 0; i < state.numTriangles * state.numTriangles; ++i)
        if (state.kij[i] > EPSILON) nonZeroKij++;
    printf("  Non-zero form factors: %d/%zu (%.2f%%)\n", nonZeroKij,
           state.numTriangles * state.numTriangles,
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

// ============================================================================
// Main (unchanged interface / reporting)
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
