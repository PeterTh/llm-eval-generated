/**
 * Room Response Simulation Benchmark
 * 
 * Hybrid MPI + OpenMP + CUDA parallel implementation.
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
#include <memory>
#include <random>
#include <vector>

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>

#include "../common/results_output.hpp"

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

bool triangleBoxOverlap(const Vec3& boxCenter, const Vec3& boxHalfSize, const Triangle& tri) {
    Vec3 v0 = tri.a - boxCenter;
    Vec3 v1 = tri.b - boxCenter;
    Vec3 v2 = tri.c - boxCenter;

    Vec3 e0 = v1 - v0;
    Vec3 e1 = v2 - v1;
    Vec3 e2 = v0 - v2;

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
    val_t r = boxHalfSize.x * std::abs(triNormal.x) +
              boxHalfSize.y * std::abs(triNormal.y) +
              boxHalfSize.z * std::abs(triNormal.z);
    if (std::abs(d) > r) return false;

    auto testAxis = [&](const Vec3& axis) {
        val_t p0 = axis.dot(v0);
        val_t p1 = axis.dot(v1);
        val_t p2 = axis.dot(v2);
        val_t rr = boxHalfSize.x * std::abs(axis.x) +
                   boxHalfSize.y * std::abs(axis.y) +
                   boxHalfSize.z * std::abs(axis.z);
        auto [minP, maxP] = minMax3(p0, p1, p2);
        return !(minP > rr || maxP < -rr);
    };

    Vec3 axes[3] = {{1,0,0}, {0,1,0}, {0,0,1}};
    Vec3 edges[3] = {e0, e1, e2};
    for (const auto& axis : axes) {
        for (const auto& edge : edges) {
            Vec3 crossAxis = axis.cross(edge);
            if (crossAxis.squaredNorm() > EPSILON) {
                if (!testAxis(crossAxis)) return false;
            }
        }
    }
    return true;
}

constexpr size_t MAX_OCTREE_TRIS = 8;
constexpr val_t MAX_OCTREE_LEAF_SIZE = 0.5f;

class Octree {
public:
    Vec3 minBound, maxBound;
    Vec3 halfExtent, center;
    std::unique_ptr<Octree> children[8];
    std::vector<size_t> triangleIndices;
    const std::vector<Triangle>* allTriangles;

    Octree() : allTriangles(nullptr) {}

    void build(const std::vector<Triangle>& triangles) {
        allTriangles = &triangles;
        if (triangles.empty()) return;

        minBound = triangles[0].a;
        maxBound = triangles[0].a;
        for (const auto& tri : triangles) {
            for (const auto* v : {&tri.a, &tri.b, &tri.c}) {
                minBound.x = std::min(minBound.x, v->x);
                minBound.y = std::min(minBound.y, v->y);
                minBound.z = std::min(minBound.z, v->z);
                maxBound.x = std::max(maxBound.x, v->x);
                maxBound.y = std::max(maxBound.y, v->y);
                maxBound.z = std::max(maxBound.z, v->z);
            }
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

        if (indices.size() <= MAX_OCTREE_TRIS ||
            (maxBound - minBound).norm() < MAX_OCTREE_LEAF_SIZE) {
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

                if (triangleBoxOverlap(childCenter, childHalfSize, tri)) {
                    childIndices[i].push_back(idx);
                }
            }
        }

        bool canSplit = false;
        for (int i = 0; i < 8; ++i) {
            if (!childIndices[i].empty() && childIndices[i].size() < indices.size()) {
                canSplit = true;
                break;
            }
        }

        if (!canSplit) {
            triangleIndices = indices;
            return;
        }

        for (int i = 0; i < 8; ++i) {
            if (!childIndices[i].empty()) {
                Vec3 childMin = center;
                Vec3 childMax = center;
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

public:
    bool rayIntersectsBox(const Vec3& p1, const Vec3& p2) const {
        Vec3 d = (p2 - p1) * 0.5f;
        Vec3 c = p1 + d - center;
        Vec3 ad = {std::abs(d.x), std::abs(d.y), std::abs(d.z)};

        if (std::abs(c.x) > halfExtent.x + ad.x) return false;
        if (std::abs(c.y) > halfExtent.y + ad.y) return false;
        if (std::abs(c.z) > halfExtent.z + ad.z) return false;

        if (std::abs(d.y * c.z - d.z * c.y) > halfExtent.y * ad.z + halfExtent.z * ad.y + EPSILON) return false;
        if (std::abs(d.z * c.x - d.x * c.z) > halfExtent.z * ad.x + halfExtent.x * ad.z + EPSILON) return false;
        if (std::abs(d.x * c.y - d.y * c.x) > halfExtent.x * ad.y + halfExtent.y * ad.x + EPSILON) return false;

        return true;
    }

    template<typename Func>
    bool applyToTris(const Vec3& p1, const Vec3& p2, Func&& func) const {
        if (!triangleIndices.empty()) {
            for (size_t idx : triangleIndices) {
                if (func(idx, (*allTriangles)[idx])) return true;
            }
            return false;
        }

        for (int i = 0; i < 8; ++i) {
            if (children[i] && children[i]->rayIntersectsBox(p1, p2)) {
                if (children[i]->applyToTris(p1, p2, func)) return true;
            }
        }
        return false;
    }
};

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
// Random Number Generation (exact MT19937 stream reproduction)
// ============================================================================

struct MT19937 {
    uint32_t state[624];
    uint32_t idx;

    explicit MT19937(uint32_t seed = 42) : idx(624) {
        state[0] = seed;
        for (uint32_t i = 1; i < 624; ++i) {
            state[i] = 1812433253u * (state[i - 1] ^ (state[i - 1] >> 30)) + i;
        }
    }

    void twist() {
        for (uint32_t i = 0; i < 227; ++i) {
            uint32_t y = (state[i] & 0x80000000u) | (state[i + 1] & 0x7fffffffu);
            uint32_t v = state[i + 397] ^ (y >> 1);
            if (y & 1u) v ^= 0x9908b0dfu;
            state[i] = v;
        }
        for (uint32_t i = 227; i < 623; ++i) {
            uint32_t y = (state[i] & 0x80000000u) | (state[i + 1] & 0x7fffffffu);
            uint32_t v = state[i - 227] ^ (y >> 1);
            if (y & 1u) v ^= 0x9908b0dfu;
            state[i] = v;
        }
        uint32_t y = (state[623] & 0x80000000u) | (state[0] & 0x7fffffffu);
        uint32_t v = state[396] ^ (y >> 1);
        if (y & 1u) v ^= 0x9908b0dfu;
        state[623] = v;
        idx = 0;
    }

    static uint32_t temper(uint32_t y) {
        y ^= (y >> 11);
        y ^= (y << 7) & 2636928640u;
        y ^= (y << 15) & 4022730752u;
        y ^= (y >> 18);
        return y;
    }

    uint32_t nextU32() {
        if (idx >= 624) twist();
        return temper(state[idx++]);
    }

    val_t rand() {
        uint32_t u = nextU32();
        return static_cast<val_t>(u) / 4294967296.0f;
    }

    void discard(uint64_t count) {
        while (count > 0) {
            if (idx >= 624) twist();
            uint64_t take = std::min<uint64_t>(count, 624u - idx);
            idx += static_cast<uint32_t>(take);
            count -= take;
        }
    }
};
static_assert(sizeof(MT19937) == 625 * sizeof(uint32_t), "MT19937 layout");

class RandomGenerator {
    MT19937 rng;
public:
    explicit RandomGenerator(uint32_t seed = 42) : rng(seed) {}
    val_t rand() { return rng.rand(); }
};

Vec3 randomPointInTriangle(const Triangle& t, RandomGenerator& rng) {
    val_t u = rng.rand();
    val_t v = rng.rand();
    if (u + v > 1.0f) {
        u = 1.0f - u;
        v = 1.0f - v;
    }
    Vec3 ab = t.b - t.a;
    Vec3 ac = t.c - t.a;
    return t.a + ab * u + ac * v;
}

val_t rayTriangleIntersect(const Vec3& orig, const Vec3& dir,
                            const Vec3& v0, const Vec3& v1, const Vec3& v2) {
    Vec3 e1 = v1 - v0;
    Vec3 e2 = v2 - v0;
    Vec3 pvec = dir.cross(e2);
    val_t det = e1.dot(pvec);

    if (std::abs(det) < EPSILON) return std::numeric_limits<val_t>::max();

    val_t invDet = 1.0f / det;
    Vec3 tvec = orig - v0;
    val_t u = tvec.dot(pvec) * invDet;
    if (u < 0.0f || u > 1.0f) return std::numeric_limits<val_t>::max();

    Vec3 qvec = tvec.cross(e1);
    val_t v = dir.dot(qvec) * invDet;
    if (v < 0.0f || u + v > 1.0f) return std::numeric_limits<val_t>::max();

    return e2.dot(qvec) * invDet;
}

bool isRayBlocked(const Vec3& from, const Vec3& to,
                  const Octree& octree,
                  size_t srcTriIdx, size_t dstTriIdx) {
    Vec3 dir = to - from;
    val_t rayLen = dir.norm();
    if (rayLen < EPSILON) return true;
    Vec3 dirNorm = dir / rayLen;

    return octree.applyToTris(from, to, [&](size_t idx, const Triangle& tri) {
        if (idx == srcTriIdx || idx == dstTriIdx) return false;
        val_t dist = rayTriangleIntersect(from, dirNorm, tri.a, tri.b, tri.c);
        if (dist > EPSILON && dist < rayLen - EPSILON) return true;
        return false;
    });
}

val_t cosPhi(const Vec3& v, const Vec3& normal) {
    val_t vNorm = v.norm();
    if (vNorm <= EPSILON) return ZERO;
    return std::max(ZERO, v.dot(normal) / vNorm);
}

val_t computeKij(size_t idxI, size_t idxJ,
                  const std::vector<Triangle>& triangles,
                  const Octree& octree,
                  RandomGenerator& rng) {
    const Triangle& triI = triangles[idxI];
    const Triangle& triJ = triangles[idxJ];

    if (triI.normal().dot(triJ.normal()) > 0.99f) return ZERO;

    val_t kij = ZERO;
    for (int r = 0; r < NUM_RAYS; ++r) {
        Vec3 pI = randomPointInTriangle(triI, rng);
        Vec3 pJ = randomPointInTriangle(triJ, rng);

        if (isRayBlocked(pI, pJ, octree, idxI, idxJ)) continue;

        Vec3 v = pJ - pI;
        val_t distSqr = v.squaredNorm();
        if (distSqr < EPSILON) continue;

        val_t cosPhiI = cosPhi(v, triI.normal());
        val_t cosPhiJ = cosPhi(-v, triJ.normal());

        if (cosPhiI <= ZERO || cosPhiJ <= ZERO) continue;

        kij += (cosPhiI * cosPhiJ) / (PI * distSqr);
    }
    return kij * INV_NUM_RAYS;
}

int computeTau(const Triangle& triI, const Triangle& triJ) {
    val_t dist = (triI.center() - triJ.center()).norm();
    return static_cast<int>(std::ceil(dist * INV_WAVE_SPEED));
}

// ============================================================================
// CUDA Device Types and Kernels
// ============================================================================

struct GVec3 { float x, y, z; };

struct GTri { GVec3 a, b, c, n; };

struct GNode {
    GVec3 center;
    GVec3 halfExtent;
    int child[8];
    int leafOffset;
    int leafCount;
};

struct RowState {
    uint32_t state[624];
    uint32_t idx;
};

static __device__ __forceinline__ GVec3 gv_add(GVec3 a, GVec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static __device__ __forceinline__ GVec3 gv_sub(GVec3 a, GVec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static __device__ __forceinline__ GVec3 gv_neg(GVec3 a) { return {-a.x, -a.y, -a.z}; }
static __device__ __forceinline__ GVec3 gv_mul(GVec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
static __device__ __forceinline__ GVec3 gv_div(GVec3 a, float s) { return {a.x / s, a.y / s, a.z / s}; }
static __device__ __forceinline__ float gv_dot(GVec3 a, GVec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static __device__ __forceinline__ GVec3 gv_cross(GVec3 a, GVec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static __device__ __forceinline__ float gv_sqnorm(GVec3 a) { return a.x * a.x + a.y * a.y + a.z * a.z; }
static __device__ __forceinline__ float gv_norm(GVec3 a) { return sqrtf(gv_sqnorm(a)); }

static __device__ __forceinline__ uint32_t mt_temper_dev(uint32_t y) {
    y ^= (y >> 11);
    y ^= (y << 7) & 2636928640u;
    y ^= (y << 15) & 4022730752u;
    y ^= (y >> 18);
    return y;
}

static __device__ __forceinline__ float rayTriangleIntersectDev(
        GVec3 orig, GVec3 dir, GVec3 v0, GVec3 v1, GVec3 v2) {
    GVec3 e1 = gv_sub(v1, v0);
    GVec3 e2 = gv_sub(v2, v0);
    GVec3 pvec = gv_cross(dir, e2);
    float det = gv_dot(e1, pvec);

    if (fabsf(det) < EPSILON) return 3.402823466e+38F;

    float invDet = 1.0f / det;
    GVec3 tvec = gv_sub(orig, v0);
    float u = gv_dot(tvec, pvec) * invDet;
    if (u < 0.0f || u > 1.0f) return 3.402823466e+38F;

    GVec3 qvec = gv_cross(tvec, e1);
    float v = gv_dot(dir, qvec) * invDet;
    if (v < 0.0f || u + v > 1.0f) return 3.402823466e+38F;

    return gv_dot(e2, qvec) * invDet;
}

static __device__ __forceinline__ bool rayIntersectsBoxDev(
        GNode nd, GVec3 p1, GVec3 p2) {
    GVec3 d = gv_mul(gv_sub(p2, p1), 0.5f);
    GVec3 c = gv_sub(gv_add(p1, d), nd.center);
    GVec3 ad = {fabsf(d.x), fabsf(d.y), fabsf(d.z)};

    if (fabsf(c.x) > nd.halfExtent.x + ad.x) return false;
    if (fabsf(c.y) > nd.halfExtent.y + ad.y) return false;
    if (fabsf(c.z) > nd.halfExtent.z + ad.z) return false;

    if (fabsf(d.y * c.z - d.z * c.y) > nd.halfExtent.y * ad.z + nd.halfExtent.z * ad.y + EPSILON) return false;
    if (fabsf(d.z * c.x - d.x * c.z) > nd.halfExtent.z * ad.x + nd.halfExtent.x * ad.z + EPSILON) return false;
    if (fabsf(d.x * c.y - d.y * c.x) > nd.halfExtent.x * ad.y + nd.halfExtent.y * ad.x + EPSILON) return false;

    return true;
}

static __device__ __forceinline__ float cosPhiDev(GVec3 v, GVec3 normal) {
    float vNorm = gv_norm(v);
    if (vNorm <= EPSILON) return 0.0f;
    float d = gv_dot(v, normal) / vNorm;
    return fmaxf(0.0f, d);
}

constexpr int J_CHUNK = 32;

__device__ __forceinline__ void mtTwistBlock(uint32_t* sState, uint32_t* sTmp, uint32_t* sTerm) {
    for (int i = threadIdx.x; i < 624; i += blockDim.x) {
        sTmp[i] = sState[i];
        sTerm[i] = 0;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 623; i += blockDim.x) {
        uint32_t y = (sTmp[i] & 0x80000000u) | (sTmp[i + 1] & 0x7fffffffu);
        uint32_t v = (y >> 1);
        if (y & 1u) v ^= 0x9908b0dfu;
        if (i < 227) v ^= sTmp[i + 397];
        sTerm[i] = v;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 623; i += blockDim.x) {
        uint32_t v = sTerm[i];
        if (i >= 227) v ^= sTerm[i - 227];
        if (i >= 454) v ^= sTerm[i - 454];
        sState[i] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t y = (sTmp[623] & 0x80000000u) | (sState[0] & 0x7fffffffu);
        uint32_t v = (y >> 1);
        if (y & 1u) v ^= 0x9908b0dfu;
        sState[623] = sState[396] ^ v;
    }
    __syncthreads();
}

__global__ void kijKernel(const GTri* __restrict__ tris, int N,
                          const GNode* __restrict__ nodes,
                          const uint32_t* __restrict__ leafTris,
                          const RowState* __restrict__ rowStates,
                          float* __restrict__ kij,
                          int rowStart) {
    const int li = blockIdx.x;
    const int i = rowStart + li;
    const int tid = threadIdx.x;

    __shared__ uint32_t sState[624];
    __shared__ uint32_t sTmp[624];
    __shared__ uint32_t sTerm[624];
    __shared__ uint32_t sIdx;
    __shared__ float sDraw[J_CHUNK * NUM_RAYS * 4];
    __shared__ int sActiveJ[J_CHUNK];
    __shared__ int sNumActive;
    __shared__ float sRay[J_CHUNK * NUM_RAYS];

    const RowState rs = rowStates[li];
    for (int t = tid; t < 624; t += blockDim.x) sState[t] = rs.state[t];
    if (tid == 0) sIdx = rs.idx;
    __syncthreads();

    const GTri triI = tris[i];

    for (int j0 = 0; j0 < N; j0 += J_CHUNK) {
        int cnt = min(J_CHUNK, N - j0);
        if (tid == 0) {
            int na = 0;
            for (int p = 0; p < cnt; ++p) {
                int j = j0 + p;
                bool active = (j != i);
                if (active) {
                    float d = gv_dot(triI.n, tris[j].n);
                    if (d > 0.99f) active = false;
                }
                if (active) sActiveJ[na++] = j;
            }
            sNumActive = na;
        }
        __syncthreads();

        int na = sNumActive;
        int totalDraws = na * NUM_RAYS * 4;
        int filled = 0;
        while (filled < totalDraws) {
            if (sIdx >= 624) {
                mtTwistBlock(sState, sTmp, sTerm);
                if (tid == 0) sIdx = 0;
                __syncthreads();
            }
            uint32_t curIdx = sIdx;
            int avail = min(624 - (int)curIdx, totalDraws - filled);
            for (int t = tid; t < avail; t += blockDim.x) {
                uint32_t u = mt_temper_dev(sState[curIdx + t]);
                sDraw[filled + t] = __uint2float_rn(u) * 2.3283064365386963e-10f;
            }
            filled += avail;
            __syncthreads();
            if (tid == 0) sIdx = curIdx + (uint32_t)avail;
            __syncthreads();
        }

        for (int w = tid; w < na * NUM_RAYS; w += blockDim.x) {
            int k = w / NUM_RAYS;
            int r = w % NUM_RAYS;
            int j = sActiveJ[k];
            const float* d = &sDraw[k * 64 + r * 4];
            const GTri triJ = tris[j];

            float u = d[0];
            float v = d[1];
            if (u + v > 1.0f) { u = 1.0f - u; v = 1.0f - v; }
            GVec3 pI = gv_add(gv_add(triI.a, gv_mul(gv_sub(triI.b, triI.a), u)),
                              gv_mul(gv_sub(triI.c, triI.a), v));

            u = d[2];
            v = d[3];
            if (u + v > 1.0f) { u = 1.0f - u; v = 1.0f - v; }
            GVec3 pJ = gv_add(gv_add(triJ.a, gv_mul(gv_sub(triJ.b, triJ.a), u)),
                              gv_mul(gv_sub(triJ.c, triJ.a), v));

            float contrib = 0.0f;
            GVec3 dir = gv_sub(pJ, pI);
            float rayLen = gv_norm(dir);
            bool blocked = (rayLen < EPSILON);
            if (!blocked) {
                GVec3 dirNorm = gv_div(dir, rayLen);
                int stack[128];
                int sp = 0;
                stack[sp++] = 0;
                while (sp > 0 && !blocked) {
                    int nid = stack[--sp];
                    GNode nd = nodes[nid];
                    if (nd.leafCount > 0) {
                        for (int q = 0; q < nd.leafCount; ++q) {
                            uint32_t idx = leafTris[nd.leafOffset + q];
                            if ((int)idx == i || (int)idx == j) continue;
                            GTri tr = tris[idx];
                            float dist = rayTriangleIntersectDev(pI, dirNorm, tr.a, tr.b, tr.c);
                            if (dist > EPSILON && dist < rayLen - EPSILON) {
                                blocked = true;
                                break;
                            }
                        }
                    } else {
                        for (int c = 0; c < 8; ++c) {
                            int ch = nd.child[c];
                            if (ch >= 0 && rayIntersectsBoxDev(nodes[ch], pI, pJ)) {
                                stack[sp++] = ch;
                            }
                        }
                    }
                }
            }
            if (!blocked) {
                GVec3 vv = gv_sub(pJ, pI);
                float distSqr = gv_sqnorm(vv);
                if (distSqr >= EPSILON) {
                    float cosPhiI = cosPhiDev(vv, triI.n);
                    float cosPhiJ = cosPhiDev(gv_neg(vv), triJ.n);
                    if (cosPhiI > 0.0f && cosPhiJ > 0.0f) {
                        contrib = (cosPhiI * cosPhiJ) / (PI * distSqr);
                    }
                }
            }
            sRay[k * NUM_RAYS + r] = contrib;
        }
        __syncthreads();

        for (int k = tid; k < na; k += blockDim.x) {
            float sum = 0.0f;
            for (int r = 0; r < NUM_RAYS; ++r) sum += sRay[k * NUM_RAYS + r];
            kij[li * N + sActiveJ[k]] = sum * INV_NUM_RAYS;
        }
        __syncthreads();
    }
}

// ============================================================================
// Simulation State
// ============================================================================

struct SimulationState {
    size_t numTriangles;
    size_t numTimesteps;

    std::vector<Triangle> triangles;
    std::vector<val_t> areas;
    std::vector<val_t> rho;
    std::vector<val_t> kijLocal;
    std::vector<int> tauLocal;
    std::vector<val_t> radE;
    std::vector<val_t> radB;
    std::vector<val_t> distances;

    Octree octree;

    size_t sourceIndex;
    size_t rowStart;
    size_t localRows;
    int rank;
    int nprocs;

    size_t idx2d(size_t i, size_t j) const { return i * numTriangles + j; }
    size_t idxTN(size_t t, size_t n) const { return t * numTriangles + n; }
};

static void cudaCheck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(err));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

static GVec3 toGVec3(const Vec3& v) { return {v.x, v.y, v.z}; }

struct FlatOctreeData {
    std::vector<GNode> nodes;
    std::vector<uint32_t> triIndices;
};

static int flattenOctree(const Octree& node, FlatOctreeData& out) {
    int id = static_cast<int>(out.nodes.size());
    GNode gn{};
    gn.center = toGVec3(node.center);
    gn.halfExtent = toGVec3(node.halfExtent);
    for (int i = 0; i < 8; ++i) gn.child[i] = -1;
    gn.leafOffset = 0;
    gn.leafCount = 0;
    out.nodes.push_back(gn);
    if (!node.triangleIndices.empty()) {
        out.nodes[id].leafOffset = static_cast<int>(out.triIndices.size());
        out.nodes[id].leafCount = static_cast<int>(node.triangleIndices.size());
        for (size_t idx : node.triangleIndices) out.triIndices.push_back(static_cast<uint32_t>(idx));
    } else {
        for (int i = 0; i < 8; ++i) {
            if (node.children[i]) {
                int cid = flattenOctree(*node.children[i], out);
                out.nodes[id].child[i] = cid;
            }
        }
    }
    return id;
}

void initializeSimulation(SimulationState& state, int subdivisions, size_t timesteps,
                          size_t sourceIdx, val_t reflectivity, int rank, int nprocs,
                          size_t rowStart, size_t localRows) {
    IcosphereMesh mesh(subdivisions, 10.0f);
    state.triangles = std::move(mesh.triangles);
    state.numTriangles = state.triangles.size();
    state.numTimesteps = timesteps;
    state.sourceIndex = sourceIdx % state.numTriangles;
    state.rank = rank;
    state.nprocs = nprocs;
    state.rowStart = rowStart;
    state.localRows = localRows;

    if (rank == 0) {
        printf("Generated icosphere mesh with %zu triangles\n", state.numTriangles);
        printf("Building octree...\n");
    }
    state.octree.build(state.triangles);

    state.areas.resize(state.numTriangles);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < state.numTriangles; ++i) {
        state.areas[i] = state.triangles[i].area();
    }

    state.rho.resize(state.numTriangles, reflectivity);
    state.kijLocal.assign(localRows * state.numTriangles, ZERO);
    state.tauLocal.assign(localRows * state.numTriangles, 0);
    state.radE.assign(timesteps * state.numTriangles, ZERO);
    state.radB.assign(timesteps * state.numTriangles, ZERO);
    state.distances.assign(state.numTriangles, ZERO);

    size_t timeOn = 0;
    size_t timeOff = timesteps / 2;
    for (size_t t = timeOn; t < timeOff; ++t) {
        state.radE[state.idxTN(t, state.sourceIndex)] = 1.0f;
    }
}

void computeTimeDelays(SimulationState& state) {
    if (state.rank == 0) printf("Computing time delays (Tau)...\n");
    const size_t N = state.numTriangles;
    #pragma omp parallel for schedule(static)
    for (size_t li = 0; li < state.localRows; ++li) {
        size_t i = state.rowStart + li;
        int* tauRow = &state.tauLocal[li * N];
        for (size_t j = 0; j < N; ++j) {
            if (i == j) continue;
            tauRow[j] = computeTau(state.triangles[i], state.triangles[j]);
        }
    }
}

// ----------------------------------------------------------------------------
// GPU Form Factor Computation
// ----------------------------------------------------------------------------

void computeFormFactors(SimulationState& state, const FlatOctreeData& flat,
                        const std::vector<uint32_t>& localRowStates) {
    if (state.rank == 0) printf("Computing form factors (Kij)...\n");
    const size_t N = state.numTriangles;
    const int localRows = static_cast<int>(state.localRows);

    GTri* dTris = nullptr;
    GNode* dNodes = nullptr;
    uint32_t* dLeaf = nullptr;
    RowState* dRowStates = nullptr;
    float* dKij = nullptr;

    cudaCheck(cudaMalloc(&dTris, N * sizeof(GTri)), "malloc tris");
    cudaCheck(cudaMalloc(&dNodes, flat.nodes.size() * sizeof(GNode)), "malloc nodes");
    cudaCheck(cudaMalloc(&dLeaf, std::max<size_t>(1, flat.triIndices.size()) * sizeof(uint32_t)), "malloc leaf");
    cudaCheck(cudaMalloc(&dRowStates, std::max<int>(1, localRows) * sizeof(RowState)), "malloc rowstates");
    cudaCheck(cudaMalloc(&dKij, std::max<int>(1, localRows) * N * sizeof(float)), "malloc kij");

    std::vector<GTri> hTris(N);
    for (size_t i = 0; i < N; ++i) {
        hTris[i].a = toGVec3(state.triangles[i].a);
        hTris[i].b = toGVec3(state.triangles[i].b);
        hTris[i].c = toGVec3(state.triangles[i].c);
        hTris[i].n = toGVec3(state.triangles[i]._normal);
    }
    cudaCheck(cudaMemcpy(dTris, hTris.data(), N * sizeof(GTri), cudaMemcpyHostToDevice), "copy tris");
    cudaCheck(cudaMemcpy(dNodes, flat.nodes.data(), flat.nodes.size() * sizeof(GNode), cudaMemcpyHostToDevice), "copy nodes");
    if (!flat.triIndices.empty()) {
        cudaCheck(cudaMemcpy(dLeaf, flat.triIndices.data(), flat.triIndices.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "copy leaf");
    }
    if (localRows > 0) {
        cudaCheck(cudaMemcpy(dRowStates, localRowStates.data(),
                             localRows * sizeof(RowState), cudaMemcpyHostToDevice), "copy rowstates");
    }

    if (localRows > 0) {
        cudaCheck(cudaMemset(dKij, 0, (size_t)localRows * N * sizeof(float)), "memset kij");
        kijKernel<<<localRows, 256>>>(dTris, (int)N, dNodes, dLeaf, dRowStates,
                                      dKij, (int)state.rowStart);
        cudaCheck(cudaGetLastError(), "kij kernel launch");
        cudaCheck(cudaDeviceSynchronize(), "kij kernel sync");
        cudaCheck(cudaMemcpy(state.kijLocal.data(), dKij,
                             (size_t)localRows * N * sizeof(float), cudaMemcpyDeviceToHost), "copy kij");
    }

    cudaCheck(cudaFree(dTris), "free tris");
    cudaCheck(cudaFree(dNodes), "free nodes");
    cudaCheck(cudaFree(dLeaf), "free leaf");
    cudaCheck(cudaFree(dRowStates), "free rowstates");
    cudaCheck(cudaFree(dKij), "free kij");

    if (state.rank == 0) {
        for (size_t i = 0; i < N; ++i) {
            if ((i + 1) % 100 == 0 || i + 1 == N) {
                printf("  Progress: %zu/%zu triangles\n", i + 1, N);
            }
        }
    }
}

void runSimulation(SimulationState& state, const std::vector<int>& counts,
                   const std::vector<int>& displs) {
    if (state.rank == 0) printf("Running wave propagation simulation...\n");
    const size_t N = state.numTriangles;
    const size_t T = state.numTimesteps;
    std::vector<val_t> sendBuf(state.localRows);
    val_t* recvBase = state.radB.data();

    for (size_t t = 0; t < T; ++t) {
        #pragma omp parallel for schedule(static)
        for (size_t li = 0; li < state.localRows; ++li) {
            size_t i = state.rowStart + li;
            val_t sumB = ZERO;
            const int* tauRow = &state.tauLocal[li * N];
            const val_t* kijRow = &state.kijLocal[li * N];

            for (size_t j = 0; j < N; ++j) {
                if (i == j) continue;
                int tauij = tauRow[j];
                if (static_cast<int>(t) < tauij) continue;
                val_t kij = kijRow[j];
                if (kij <= ZERO) continue;
                size_t srcTime = t - static_cast<size_t>(tauij);
                val_t radJ = state.radB[state.idxTN(srcTime, j)];
                if (radJ <= ZERO) continue;
                sumB += std::min(kij * state.areas[j], ONE) * radJ;
            }
            val_t val = state.rho[i] * sumB + state.radE[state.idxTN(t, i)];
            state.radB[state.idxTN(t, i)] = val;
            sendBuf[li] = val;
        }

        val_t* recvRow = recvBase + t * N;
        MPI_Allgatherv(sendBuf.data(), (int)state.localRows, MPI_FLOAT,
                       recvRow, counts.data(), displs.data(), MPI_FLOAT,
                       MPI_COMM_WORLD);

        if (state.rank == 0 && ((t + 1) % 10 == 0 || t + 1 == T)) {
            printf("  Timestep %zu/%zu\n", t + 1, T);
        }
    }
}

void computeDistances(SimulationState& state, const std::vector<int>& counts,
                      const std::vector<int>& displs) {
    if (state.rank == 0) printf("Computing distances via cross-correlation...\n");
    const size_t T = state.numTimesteps;
    std::vector<val_t> localDist(state.localRows);

    #pragma omp parallel for schedule(static)
    for (size_t li = 0; li < state.localRows; ++li) {
        size_t i = state.rowStart + li;
        val_t maxCorr = ZERO;
        int bestT = 0;

        for (size_t t = 0; t < T; ++t) {
            val_t sum = ZERO;
            for (size_t tt = t; tt < T; ++tt) {
                val_t pB = state.radB[state.idxTN(tt, i)];
                val_t pS = state.radB[state.idxTN(tt - t, state.sourceIndex)];
                sum += pS * pB;
            }
            if (sum > maxCorr) {
                maxCorr = sum;
                bestT = static_cast<int>(t);
            }
        }
        localDist[li] = WAVE_SPEED * static_cast<val_t>(bestT);
    }

    MPI_Allgatherv(localDist.data(), (int)state.localRows, MPI_FLOAT,
                   state.distances.data(), counts.data(), displs.data(), MPI_FLOAT,
                   MPI_COMM_WORLD);
}

bool validateResults(const SimulationState& state, long long nonZeroKij) {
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
            if (state.radB[state.idxTN(t, i)] > EPSILON) {
                receivedEnergy++;
                break;
            }
        }
    }

    printf("  Triangles receiving energy: %d/%zu\n", receivedEnergy, state.numTriangles);

    if (receivedEnergy == 0) {
        printf("  ERROR: No triangles received energy - simulation failed\n");
        return false;
    }

    printf("  Non-zero form factors: %lld/%zu (%.2f%%)\n",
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
    MPI_Init(&argc, &argv);
    int rank = 0, nprocs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    MPI_Comm sharedComm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &sharedComm);
    int localRank = 0, localSize = 1;
    MPI_Comm_rank(sharedComm, &localRank);
    MPI_Comm_size(sharedComm, &localSize);

    int deviceCount = 0;
    cudaError_t devErr = cudaGetDeviceCount(&deviceCount);
    if (devErr != cudaSuccess || deviceCount == 0) {
        if (rank == 0) fprintf(stderr, "CUDA device unavailable\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int devId = localRank % deviceCount;
    cudaCheck(cudaSetDevice(devId), "set device");

    if (getenv("OMP_NUM_THREADS") == nullptr) {
        int procs = omp_get_num_procs();
        int threads = std::max(1, procs / std::max(1, localSize));
        threads = std::min(threads, 64);
        omp_set_num_threads(threads);
    }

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

    int subdivisions = getSubdivisionsForTriangleCount(targetTriangles);

    if (rank == 0) {
        printf("Room Response Simulation Benchmark\n");
        printf("===================================\n");
        printf("Target triangles: %d (using %d subdivisions)\n", targetTriangles, subdivisions);
        printf("Timesteps: %d\n", timesteps);
        printf("Source triangle: %d\n", sourceIdx);
        printf("Reflectivity: %.2f\n", reflectivity);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("\n");
    }

    int totalTris;
    {
        int triangles = 20;
        for (int i = 0; i < subdivisions; ++i) triangles *= 4;
        totalTris = triangles;
    }
    int baseRows = totalTris / nprocs;
    int remRows = totalTris % nprocs;
    int rowStart = rank * baseRows + std::min(rank, remRows);
    int localRows = baseRows + (rank < remRows ? 1 : 0);

    std::vector<int> counts(nprocs), displs(nprocs);
    for (int p = 0; p < nprocs; ++p) {
        int b = totalTris / nprocs;
        int r = totalTris % nprocs;
        counts[p] = b + (p < r ? 1 : 0);
        displs[p] = p * b + std::min(p, r);
    }

    SimulationState state;
    initializeSimulation(state, subdivisions, static_cast<size_t>(timesteps),
                         static_cast<size_t>(sourceIdx), reflectivity,
                         rank, nprocs, (size_t)rowStart, (size_t)localRows);

    if (rank == 0) printf("\n");

    FlatOctreeData flat;
    flat.nodes.reserve(4096);
    flat.triIndices.reserve(state.numTriangles * 2);
    flattenOctree(state.octree, flat);

    auto startPre = std::chrono::high_resolution_clock::now();

    computeTimeDelays(state);

    // Generate exact per-row MT19937 start states sequentially.
    std::vector<long long> rowDraws(state.numTriangles, 0);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < state.numTriangles; ++i) {
        const Vec3 ni = state.triangles[i]._normal;
        long long cnt = 0;
        for (size_t j = 0; j < state.numTriangles; ++j) {
            if (i == j) continue;
            if (ni.dot(state.triangles[j]._normal) > 0.99f) continue;
            cnt++;
        }
        rowDraws[i] = cnt * (long long)(NUM_RAYS * 4);
    }

    std::vector<uint32_t> allRowStates;
    std::vector<uint32_t> localRowStates((size_t)localRows * (sizeof(MT19937) / sizeof(uint32_t)));
    if (rank == 0) {
        allRowStates.resize(state.numTriangles * (sizeof(MT19937) / sizeof(uint32_t)));
        MT19937 rng(42);
        for (size_t i = 0; i < state.numTriangles; ++i) {
            memcpy(&allRowStates[i * 625], &rng, sizeof(MT19937));
            rng.discard((uint64_t)rowDraws[i]);
        }
        // Scatter to all ranks including self
        std::vector<int> scounts(nprocs), sdispls(nprocs);
        for (int p = 0; p < nprocs; ++p) {
            scounts[p] = counts[p] * 625;
            sdispls[p] = displs[p] * 625;
        }
        MPI_Scatterv(allRowStates.data(), scounts.data(), sdispls.data(), MPI_UINT32_T,
                     localRowStates.data(), localRows * 625, MPI_UINT32_T, 0, MPI_COMM_WORLD);
    } else {
        MPI_Scatterv(nullptr, nullptr, nullptr, MPI_UINT32_T,
                     localRowStates.data(), localRows * 625, MPI_UINT32_T, 0, MPI_COMM_WORLD);
    }

    computeFormFactors(state, flat, localRowStates);

    MPI_Barrier(MPI_COMM_WORLD);
    auto endPre = std::chrono::high_resolution_clock::now();
    auto preDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endPre - startPre).count();

    if (rank == 0) {
        printf("Precomputation time: %ld ms\n", preDuration);
        printf("\n");
    }

    auto startSim = std::chrono::high_resolution_clock::now();
    runSimulation(state, counts, displs);
    MPI_Barrier(MPI_COMM_WORLD);
    auto endSim = std::chrono::high_resolution_clock::now();
    auto simDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endSim - startSim).count();

    if (rank == 0) {
        printf("Simulation time: %ld ms\n", simDuration);
        printf("\n");
    }

    auto startDist = std::chrono::high_resolution_clock::now();
    computeDistances(state, counts, displs);
    MPI_Barrier(MPI_COMM_WORLD);
    auto endDist = std::chrono::high_resolution_clock::now();
    auto distDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endDist - startDist).count();
    long totalTime = std::chrono::duration_cast<std::chrono::milliseconds>(endDist - startPre).count();
    MPI_Allreduce(MPI_IN_PLACE, &totalTime, 1, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Distance computation time: %ld ms\n", distDuration);
        printf("\n");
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
    }

    long long localNonZero = 0;
    #pragma omp parallel for schedule(static) reduction(+:localNonZero)
    for (size_t k = 0; k < state.kijLocal.size(); ++k) {
        if (state.kijLocal[k] > EPSILON) localNonZero++;
    }
    long long globalNonZero = 0;
    MPI_Reduce(&localNonZero, &globalNonZero, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        uint64_t hash = computeHash(state);
        printf("  Result hash: %016lX\n", hash);
        printf("\n");

        if (printResults) {
            std::vector<double> distData(state.distances.begin(), state.distances.end());
            print_results(distData, "Distances");
        }

        int status = 0;
        if (validate) {
            if (!validateResults(state, globalNonZero)) status = 1;
        }
        MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Finalize();
        return status;
    } else {
        int status = 0;
        MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Finalize();
        return status;
    }
}
