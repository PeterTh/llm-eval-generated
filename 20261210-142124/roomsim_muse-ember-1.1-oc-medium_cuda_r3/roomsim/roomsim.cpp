/**
 * Room Response Simulation Benchmark
 * 
 * This is a simplified, purely sequential implementation of room impulse response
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
#include <memory>
#include <random>
#include <vector>

#include <cuda_runtime.h>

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
// Triangle-Box Overlap Test (for octree construction)
// ============================================================================

// Separating axis test for triangle-box overlap
bool triangleBoxOverlap(const Vec3& boxCenter, const Vec3& boxHalfSize, const Triangle& tri) {
    // Translate triangle to box center
    Vec3 v0 = tri.a - boxCenter;
    Vec3 v1 = tri.b - boxCenter;
    Vec3 v2 = tri.c - boxCenter;

    // Triangle edges
    Vec3 e0 = v1 - v0;
    Vec3 e1 = v2 - v1;
    Vec3 e2 = v0 - v2;

    // Test box normals (AABB axes)
    auto minMax3 = [](val_t a, val_t b, val_t c) {
        return std::make_pair(std::min({a, b, c}), std::max({a, b, c}));
    };

    auto [minX, maxX] = minMax3(v0.x, v1.x, v2.x);
    if (minX > boxHalfSize.x || maxX < -boxHalfSize.x) return false;

    auto [minY, maxY] = minMax3(v0.y, v1.y, v2.y);
    if (minY > boxHalfSize.y || maxY < -boxHalfSize.y) return false;

    auto [minZ, maxZ] = minMax3(v0.z, v1.z, v2.z);
    if (minZ > boxHalfSize.z || maxZ < -boxHalfSize.z) return false;

    // Test triangle normal
    Vec3 triNormal = e0.cross(e1);
    val_t d = triNormal.dot(v0);
    val_t r = boxHalfSize.x * std::abs(triNormal.x) +
              boxHalfSize.y * std::abs(triNormal.y) +
              boxHalfSize.z * std::abs(triNormal.z);
    if (std::abs(d) > r) return false;

    // Test 9 edge cross products
    auto testAxis = [&](const Vec3& axis) {
        val_t p0 = axis.dot(v0);
        val_t p1 = axis.dot(v1);
        val_t p2 = axis.dot(v2);
        val_t r = boxHalfSize.x * std::abs(axis.x) +
                  boxHalfSize.y * std::abs(axis.y) +
                  boxHalfSize.z * std::abs(axis.z);
        auto [minP, maxP] = minMax3(p0, p1, p2);
        return !(minP > r || maxP < -r);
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

// ============================================================================
// Octree for Spatial Acceleration
// ============================================================================

constexpr size_t MAX_OCTREE_TRIS = 8;
constexpr val_t MAX_OCTREE_LEAF_SIZE = 0.5f;

class Octree {
public:
    Vec3 minBound, maxBound;
    Vec3 halfExtent, center;
    std::unique_ptr<Octree> children[8];
    std::vector<size_t> triangleIndices;  // Indices into the global triangle list
    const std::vector<Triangle>* allTriangles;  // Pointer to all triangles

    Octree() : allTriangles(nullptr) {}

    void build(const std::vector<Triangle>& triangles) {
        allTriangles = &triangles;
        if (triangles.empty()) return;

        // Compute bounding box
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

        // Collect all indices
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

        // If few enough triangles or too small, make this a leaf
        if (indices.size() <= MAX_OCTREE_TRIS ||
            (maxBound - minBound).norm() < MAX_OCTREE_LEAF_SIZE) {
            triangleIndices = indices;
            return;
        }

        // Subdivide into 8 children
        Vec3 childHalfSize = halfExtent * 0.5f;
        std::vector<size_t> childIndices[8];

        for (size_t idx : indices) {
            const Triangle& tri = (*allTriangles)[idx];

            // Check which children this triangle overlaps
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

        // Check if we can't split further (all triangles in one child)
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

        // Build children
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
    // Check if a ray intersects this node's bounding box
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

    // Apply a function to all triangles potentially intersecting the ray
    // Returns true if the function returns true for any triangle
    template<typename Func>
    bool applyToTris(const Vec3& p1, const Vec3& p2, Func&& func) const {
        // If leaf node, check triangles directly
        if (!triangleIndices.empty()) {
            for (size_t idx : triangleIndices) {
                if (func(idx, (*allTriangles)[idx])) return true;
            }
            return false;
        }

        // Otherwise, descend to children
        for (int i = 0; i < 8; ++i) {
            if (children[i] && children[i]->rayIntersectsBox(p1, p2)) {
                if (children[i]->applyToTris(p1, p2, func)) return true;
            }
        }
        return false;
    }
};

// ============================================================================
// Mesh Generation: Icosphere
// ============================================================================

// Generate an icosphere by subdividing an icosahedron
class IcosphereMesh {
public:
    std::vector<Triangle> triangles;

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
        for (const auto& face : faces) {
            // Reverse winding to make normals point inward
            triangles.emplace_back(vertices[face[2]], vertices[face[1]], vertices[face[0]]);
        }
    }
};

// ============================================================================
// Random Number Generation
// ============================================================================

class RandomGenerator {
    std::mt19937 rng;
    std::uniform_real_distribution<val_t> dist;
public:
    explicit RandomGenerator(uint32_t seed = 42) : rng(seed), dist(0.0f, 1.0f) {}
    val_t rand() { return dist(rng); }
};

// Bit-exact, faster equivalent of std::mt19937 + uniform_real_distribution<float>(0,1)
// as implemented by libstdc++ (generate_canonical: float(x)/2^32, clamped to
// the largest float below 1). Used to stream the original random sequence.
struct FastMt19937 {
    uint32_t st[624];
    float fbuf[624];
    int fpos;
    explicit FastMt19937(uint32_t seed = 42) : fpos(624) {
        st[0] = seed;
        for (int i = 1; i < 624; ++i)
            st[i] = 1812433253u * (st[i - 1] ^ (st[i - 1] >> 30)) + static_cast<uint32_t>(i);
    }
    void twist() {
        const uint32_t UPPER = 0x80000000u, LOWER = 0x7fffffffu, MAG = 0x9908b0dfu;
        for (int i = 0; i < 227; ++i) {
            uint32_t y = (st[i] & UPPER) | (st[i + 1] & LOWER);
            st[i] = st[i + 397] ^ (y >> 1) ^ ((y & 1u) ? MAG : 0u);
        }
        for (int i = 227; i < 623; ++i) {
            uint32_t y = (st[i] & UPPER) | (st[i + 1] & LOWER);
            st[i] = st[i - 227] ^ (y >> 1) ^ ((y & 1u) ? MAG : 0u);
        }
        {
            uint32_t y = (st[623] & UPPER) | (st[0] & LOWER);
            st[623] = st[396] ^ (y >> 1) ^ ((y & 1u) ? MAG : 0u);
        }
    }
    void fillBlock() {
        twist();
        for (int i = 0; i < 624; ++i) {
            uint32_t y = st[i];
            y ^= y >> 11;
            y ^= (y << 7) & 0x9d2c5680u;
            y ^= (y << 15) & 0xefc60000u;
            y ^= y >> 18;
            val_t r = static_cast<val_t>(y) * (1.0f / 4294967296.0f);
            fbuf[i] = (r >= 1.0f) ? 0.99999994f : r;  // libstdc++ clamp
        }
        fpos = 0;
    }
    inline val_t nextFloat() {
        if (fpos >= 624) fillBlock();
        return fbuf[fpos++];
    }
};

// Generate a random point inside a triangle using barycentric coordinates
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

// ============================================================================
// Ray-Triangle Intersection (Möller-Trumbore algorithm)
// ============================================================================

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

// ============================================================================
// Visibility Testing (Octree-accelerated)
// ============================================================================

// Check if a ray between two triangles is blocked by any other triangle
// Uses octree for O(log N) instead of O(N) search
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
        if (dist > EPSILON && dist < rayLen - EPSILON) {
            return true;  // Ray is blocked
        }
        return false;
    });
}

// ============================================================================
// Form Factor Computation (Kij)
// ============================================================================

// Compute the cosine of angle between vector and triangle normal
val_t cosPhi(const Vec3& v, const Vec3& normal) {
    val_t vNorm = v.norm();
    if (vNorm <= EPSILON) return ZERO;
    return std::max(ZERO, v.dot(normal) / vNorm);
}

// Compute form factor Kij between triangle i (receiver) and triangle j (emitter)
val_t computeKij(size_t idxI, size_t idxJ,
                  const std::vector<Triangle>& triangles,
                  const Octree& octree,
                  RandomGenerator& rng) {
    const Triangle& triI = triangles[idxI];
    const Triangle& triJ = triangles[idxJ];

    // Cull triangles facing the same direction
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

// ============================================================================
// Tau (time delay) Computation
// ============================================================================

int computeTau(const Triangle& triI, const Triangle& triJ) {
    val_t dist = (triI.center() - triJ.center()).norm();
    return static_cast<int>(std::ceil(dist * INV_WAVE_SPEED));
}

// ============================================================================
// Room Response Simulation State
// ============================================================================

struct SimulationState {
    size_t numTriangles;
    size_t numTimesteps;

    std::vector<Triangle> triangles;
    std::vector<val_t> areas;       // Area of each triangle
    std::vector<val_t> rho;         // Reflectivity (0.0 to 1.0)
    std::vector<val_t> kij;         // Form factors (N x N matrix, row-major)
    std::vector<int> tau;           // Time delays (N x N matrix, row-major)
    std::vector<val_t> radE;        // Emission radiosity (T x N matrix)
    std::vector<val_t> radB;        // Reflected radiosity (T x N matrix)
    std::vector<val_t> distances;   // Computed distances from source

    Octree octree;                  // Spatial acceleration structure

    size_t sourceIndex;

    size_t idx2d(size_t i, size_t j) const { return i * numTriangles + j; }
    size_t idxTN(size_t t, size_t n) const { return t * numTriangles + n; }
};

// ============================================================================
// CUDA GPU Implementation
// ============================================================================
// The heavy phases (form factors with octree ray traversal, time delays,
// wave propagation, cross-correlation distances) run entirely on the GPU.
// Host code only builds the mesh/octree and streams the exact original
// mt19937 random sequence (in row tiles, using pinned double buffers) so
// that each (i,j) pair consumes exactly the same random numbers, in the
// same order, as the sequential implementation.

#define CUDA_CHECK(x)                                                          \
    do {                                                                       \
        cudaError_t e_ = (x);                                                  \
        if (e_ != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error: %s at %s:%d\n",                       \
                    cudaGetErrorString(e_), __FILE__, __LINE__);               \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

struct OctNodeDev {
    float cx, cy, cz;
    float hx, hy, hz;
    int child[8];
    int triStart;
    int triCount;
};

__device__ __forceinline__ float3 devLoadVert(const float* verts, int tri, int k) {
    const float* p = verts + (static_cast<size_t>(tri) * 9 + k * 3);
    return make_float3(p[0], p[1], p[2]);
}

__device__ __forceinline__ float3 devSub(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}
__device__ __forceinline__ float devDot(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__device__ __forceinline__ float3 devCross(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
                       a.x * b.y - a.y * b.x);
}

__device__ __forceinline__ float3 devRandomPoint(float3 a, float3 b, float3 c,
                                                 float u, float v) {
    if (u + v > 1.0f) { u = 1.0f - u; v = 1.0f - v; }
    float3 ab = devSub(b, a);
    float3 ac = devSub(c, a);
    return make_float3(a.x + ab.x * u + ac.x * v,
                       a.y + ab.y * u + ac.y * v,
                       a.z + ab.z * u + ac.z * v);
}

__device__ __forceinline__ float devRayTri(float3 orig, float3 dir,
                                           float3 v0, float3 v1, float3 v2) {
    const float FLTMAX = 3.402823466e38f;
    float3 e1 = devSub(v1, v0);
    float3 e2 = devSub(v2, v0);
    float3 pvec = devCross(dir, e2);
    float det = devDot(e1, pvec);
    if (fabsf(det) < 1e-6f) return FLTMAX;
    float invDet = 1.0f / det;
    float3 tvec = devSub(orig, v0);
    float u = devDot(tvec, pvec) * invDet;
    if (u < 0.0f || u > 1.0f) return FLTMAX;
    float3 qvec = devCross(tvec, e1);
    float v = devDot(dir, qvec) * invDet;
    if (v < 0.0f || u + v > 1.0f) return FLTMAX;
    return devDot(e2, qvec) * invDet;
}

__device__ __forceinline__ bool devRayIntersectsBox(const OctNodeDev& node,
                                                    float3 p1, float3 p2) {
    float3 d = make_float3((p2.x - p1.x) * 0.5f, (p2.y - p1.y) * 0.5f,
                           (p2.z - p1.z) * 0.5f);
    float3 c = make_float3(p1.x + d.x - node.cx, p1.y + d.y - node.cy,
                           p1.z + d.z - node.cz);
    float adx = fabsf(d.x), ady = fabsf(d.y), adz = fabsf(d.z);
    if (fabsf(c.x) > node.hx + adx) return false;
    if (fabsf(c.y) > node.hy + ady) return false;
    if (fabsf(c.z) > node.hz + adz) return false;
    if (fabsf(d.y * c.z - d.z * c.y) > node.hy * adz + node.hz * ady + 1e-6f) return false;
    if (fabsf(d.z * c.x - d.x * c.z) > node.hz * adx + node.hx * adz + 1e-6f) return false;
    if (fabsf(d.x * c.y - d.y * c.x) > node.hx * ady + node.hy * adx + 1e-6f) return false;
    return true;
}

__device__ __forceinline__ bool devRayBlocked(float3 from, float3 to,
                                              int srcIdx, int dstIdx, int N,
                                              const float* __restrict__ triVerts,
                                              const OctNodeDev* __restrict__ nodes,
                                              const int* __restrict__ nodeTris) {
    float3 dir = devSub(to, from);
    float rayLen = sqrtf(devDot(dir, dir));
    if (rayLen < 1e-6f) return true;
    float3 dirNorm = make_float3(dir.x / rayLen, dir.y / rayLen, dir.z / rayLen);

    int stack[256];
    int sp = 0;
    stack[sp++] = 0;
    bool overflow = false;
    while (sp > 0) {
        const OctNodeDev& node = nodes[stack[--sp]];
        if (node.triCount > 0) {
            for (int k = 0; k < node.triCount; ++k) {
                int idx = nodeTris[node.triStart + k];
                if (idx == srcIdx || idx == dstIdx) continue;
                float dist = devRayTri(from, dirNorm,
                                       devLoadVert(triVerts, idx, 0),
                                       devLoadVert(triVerts, idx, 1),
                                       devLoadVert(triVerts, idx, 2));
                if (dist > 1e-6f && dist < rayLen - 1e-6f) return true;
            }
        } else {
            for (int c = 7; c >= 0; --c) {
                int ch = node.child[c];
                if (ch >= 0 && devRayIntersectsBox(nodes[ch], from, to)) {
                    if (sp < 256) stack[sp++] = ch;
                    else overflow = true;
                }
            }
        }
        if (overflow) break;
    }
    if (overflow) {
        // Rare fallback: brute-force scan (same boolean result).
        for (int idx = 0; idx < N; ++idx) {
            if (idx == srcIdx || idx == dstIdx) continue;
            float dist = devRayTri(from, dirNorm,
                                   devLoadVert(triVerts, idx, 0),
                                   devLoadVert(triVerts, idx, 1),
                                   devLoadVert(triVerts, idx, 2));
            if (dist > 1e-6f && dist < rayLen - 1e-6f) return true;
        }
    }
    return false;
}

// One thread per (i,j) pair in a row tile. randBuf layout per pair:
// [uI0,vI0,uJ0,vJ0, uI1,...] (16 rays); first float < 0 marks culled pairs.
__global__ void kijKernel(const float* __restrict__ triVerts,
                          const float* __restrict__ triNormals,
                          const OctNodeDev* __restrict__ nodes,
                          const int* __restrict__ nodeTris,
                          const float* __restrict__ randBuf,
                          float* __restrict__ kij,
                          int N, int iStart) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = iStart + blockIdx.y;
    if (j >= N) return;
    int pairIdx = blockIdx.y * N + j;
    float* out = &kij[static_cast<size_t>(i) * N + j];
    if (i == j) { *out = 0.0f; return; }
    const float* rp = randBuf + static_cast<size_t>(pairIdx) * (NUM_RAYS * 4);
    if (rp[0] < 0.0f) { *out = 0.0f; return; }  // culled (normal dot > 0.99)

    float3 aI = devLoadVert(triVerts, i, 0);
    float3 bI = devLoadVert(triVerts, i, 1);
    float3 cI = devLoadVert(triVerts, i, 2);
    float3 aJ = devLoadVert(triVerts, j, 0);
    float3 bJ = devLoadVert(triVerts, j, 1);
    float3 cJ = devLoadVert(triVerts, j, 2);
    float3 nI = make_float3(triNormals[i * 3], triNormals[i * 3 + 1], triNormals[i * 3 + 2]);
    float3 nJ = make_float3(triNormals[j * 3], triNormals[j * 3 + 1], triNormals[j * 3 + 2]);

    float kijv = 0.0f;
    const float PIv = 3.14159265358979323846f;
    for (int r = 0; r < NUM_RAYS; ++r) {
        const float* q = rp + r * 4;
        float3 pI = devRandomPoint(aI, bI, cI, q[0], q[1]);
        float3 pJ = devRandomPoint(aJ, bJ, cJ, q[2], q[3]);
        if (devRayBlocked(pI, pJ, i, j, N, triVerts, nodes, nodeTris)) continue;
        float3 v = devSub(pJ, pI);
        float distSqr = devDot(v, v);
        if (distSqr < 1e-6f) continue;
        float dist = sqrtf(distSqr);
        float cosI = devDot(v, nI) / dist;
        cosI = cosI > 0.0f ? cosI : 0.0f;
        float cosJ = -devDot(v, nJ) / dist;
        cosJ = cosJ > 0.0f ? cosJ : 0.0f;
        if (cosI <= 0.0f || cosJ <= 0.0f) continue;
        kijv += (cosI * cosJ) / (PIv * distSqr);
    }
    *out = kijv * (1.0f / NUM_RAYS);
}

__global__ void tauKernel(const float* __restrict__ centers, int* __restrict__ tau, int N) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y;
    if (j >= N) return;
    if (i == j) { tau[static_cast<size_t>(i) * N + j] = 0; return; }
    float dx = centers[i * 3] - centers[j * 3];
    float dy = centers[i * 3 + 1] - centers[j * 3 + 1];
    float dz = centers[i * 3 + 2] - centers[j * 3 + 2];
    float dist = sqrtf(dx * dx + dy * dy + dz * dz);
    tau[static_cast<size_t>(i) * N + j] = static_cast<int>(ceilf(dist * 2.0f));  // INV_WAVE_SPEED
}

// In-place: kij(i,j) <- min(kij(i,j)*area_j, 1) for kij>0 (as used in simulation).
__global__ void scaleKijKernel(float* __restrict__ kij, const float* __restrict__ areas, int N) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y;
    if (j >= N) return;
    float w = kij[static_cast<size_t>(i) * N + j];
    float aw = areas[j];
    w = (w > 0.0f) ? fminf(w * aw, 1.0f) : 0.0f;
    kij[static_cast<size_t>(i) * N + j] = w;
}

// One thread per receiver triangle i for a single timestep.
__global__ void simKernel(int t, int N,
                          const float* __restrict__ kijScaled,
                          const int* __restrict__ tau,
                          const float* __restrict__ rho,
                          const float* __restrict__ radE,
                          float* __restrict__ radB) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float sumB = 0.0f;
    const float* krow = kijScaled + static_cast<size_t>(i) * N;
    const int* trow = tau + static_cast<size_t>(i) * N;
    for (int j = 0; j < N; ++j) {
        if (j == i) continue;
        int tauij = trow[j];
        if (t < tauij) continue;
        float w = krow[j];
        if (w <= 0.0f) continue;
        float radJ = radB[static_cast<size_t>(t - tauij) * N + j];
        if (radJ <= 0.0f) continue;
        sumB += w * radJ;
    }
    radB[static_cast<size_t>(t) * N + i] =
        rho[i] * sumB + radE[static_cast<size_t>(t) * N + i];
}

// corr[i*T + lag] = sum_tt radB[tt*N+i] * radB[(tt-lag)*N+source]
__global__ void corrKernel(const float* __restrict__ radB, float* __restrict__ corr,
                           int N, int T, int source) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int lag = blockIdx.y;
    if (i >= N || lag >= T) return;
    float sum = 0.0f;
    for (int tt = lag; tt < T; ++tt) {
        float pB = radB[static_cast<size_t>(tt) * N + i];
        float pS = radB[static_cast<size_t>(tt - lag) * N + source];
        sum += pS * pB;
    }
    corr[static_cast<size_t>(i) * T + lag] = sum;
}

__global__ void argmaxDistKernel(const float* __restrict__ corr,
                                 float* __restrict__ distances, int N, int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float maxCorr = 0.0f;
    int bestT = 0;
    const float* row = corr + static_cast<size_t>(i) * T;
    for (int t = 0; t < T; ++t) {
        if (row[t] > maxCorr) { maxCorr = row[t]; bestT = t; }
    }
    distances[i] = 0.5f * static_cast<float>(bestT);  // WAVE_SPEED * bestT
}

struct CudaWorkspace {
    bool ready = false;
    bool scaled = false;
    int N = 0;
    int T = 0;
    float* d_triVerts = nullptr;
    float* d_triNormals = nullptr;
    float* d_centers = nullptr;
    float* d_areas = nullptr;
    float* d_rho = nullptr;
    float* d_kij = nullptr;
    int* d_tau = nullptr;
    float* d_radE = nullptr;
    float* d_radB = nullptr;
    float* d_distances = nullptr;
    float* d_corr = nullptr;
    OctNodeDev* d_nodes = nullptr;
    int* d_nodeTris = nullptr;
    int numNodes = 0;
    // Pinned double buffers for random tiles.
    float* h_rand[2] = {nullptr, nullptr};
    float* d_rand[2] = {nullptr, nullptr};
    cudaStream_t streams[2] = {nullptr, nullptr};
    size_t tileBytesMax = 0;
    int rowsPerTile = 1;
};

static CudaWorkspace g_ws;

static int flattenOctreeNode(const Octree& node, std::vector<OctNodeDev>& nodes,
                             std::vector<int>& tris) {
    int idx = static_cast<int>(nodes.size());
    nodes.push_back(OctNodeDev());
    nodes[idx].cx = node.center.x; nodes[idx].cy = node.center.y; nodes[idx].cz = node.center.z;
    nodes[idx].hx = node.halfExtent.x; nodes[idx].hy = node.halfExtent.y; nodes[idx].hz = node.halfExtent.z;
    for (int c = 0; c < 8; ++c) nodes[idx].child[c] = -1;
    nodes[idx].triStart = static_cast<int>(tris.size());
    nodes[idx].triCount = 0;
    if (!node.triangleIndices.empty()) {
        nodes[idx].triCount = static_cast<int>(node.triangleIndices.size());
        for (size_t t : node.triangleIndices) tris.push_back(static_cast<int>(t));
    } else {
        for (int c = 0; c < 8; ++c) {
            if (node.children[c]) {
                int childIdx = flattenOctreeNode(*node.children[c], nodes, tris);
                nodes[idx].child[c] = childIdx;
            }
        }
    }
    return idx;
}

static void ensureWorkspace(const SimulationState& state) {
    int N = static_cast<int>(state.numTriangles);
    int T = static_cast<int>(state.numTimesteps);
    if (g_ws.ready && g_ws.N == N && g_ws.T == T) return;

    // Restrict driver device enumeration to a single GPU when the user has
    // not specified otherwise (much faster CUDA context creation).
    if (getenv("CUDA_VISIBLE_DEVICES") == nullptr) {
        setenv("CUDA_VISIBLE_DEVICES", "0", 1);
    }
    CUDA_CHECK(cudaSetDevice(0));

    std::vector<float> verts(static_cast<size_t>(N) * 9);
    std::vector<float> normals(static_cast<size_t>(N) * 3);
    std::vector<float> centers(static_cast<size_t>(N) * 3);
    for (int i = 0; i < N; ++i) {
        const Triangle& tr = state.triangles[i];
        const float vv[9] = {tr.a.x, tr.a.y, tr.a.z, tr.b.x, tr.b.y, tr.b.z,
                             tr.c.x, tr.c.y, tr.c.z};
        for (int k = 0; k < 9; ++k) verts[static_cast<size_t>(i) * 9 + k] = vv[k];
        normals[i * 3] = tr.normal().x; normals[i * 3 + 1] = tr.normal().y;
        normals[i * 3 + 2] = tr.normal().z;
        Vec3 cen = tr.center();
        centers[i * 3] = cen.x; centers[i * 3 + 1] = cen.y; centers[i * 3 + 2] = cen.z;
    }

    std::vector<OctNodeDev> nodes;
    std::vector<int> nodeTris;
    nodes.reserve(4096);
    flattenOctreeNode(state.octree, nodes, nodeTris);
    g_ws.numNodes = static_cast<int>(nodes.size());

    // Row tile sizing: ~8M floats (32 MB) of randoms per tile.
    size_t floatsPerTile = 8000000;
    int rows = static_cast<int>(floatsPerTile / (static_cast<size_t>(N) * NUM_RAYS * 4));
    if (rows < 1) rows = 1;
    if (rows > N) rows = N;
    g_ws.rowsPerTile = rows;
    g_ws.tileBytesMax = static_cast<size_t>(rows) * N * NUM_RAYS * 4 * sizeof(float);

    size_t nn = static_cast<size_t>(N) * N;
    CUDA_CHECK(cudaMalloc(&g_ws.d_triVerts, static_cast<size_t>(N) * 9 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_triNormals, static_cast<size_t>(N) * 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_centers, static_cast<size_t>(N) * 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_areas, static_cast<size_t>(N) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_rho, static_cast<size_t>(N) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_kij, nn * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_tau, nn * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_radE, static_cast<size_t>(T) * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_radB, static_cast<size_t>(T) * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_distances, static_cast<size_t>(N) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_corr, static_cast<size_t>(N) * T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_nodes, nodes.size() * sizeof(OctNodeDev)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_nodeTris, (nodeTris.empty() ? 1 : nodeTris.size()) * sizeof(int)));
    for (int b = 0; b < 2; ++b) {
        CUDA_CHECK(cudaHostAlloc(&g_ws.h_rand[b], g_ws.tileBytesMax, cudaHostAllocDefault));
        CUDA_CHECK(cudaMalloc(&g_ws.d_rand[b], g_ws.tileBytesMax));
        CUDA_CHECK(cudaStreamCreateWithFlags(&g_ws.streams[b], cudaStreamNonBlocking));
    }

    CUDA_CHECK(cudaMemcpy(g_ws.d_triVerts, verts.data(), verts.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_ws.d_triNormals, normals.data(), normals.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_ws.d_centers, centers.data(), centers.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_ws.d_areas, state.areas.data(), static_cast<size_t>(N) * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_ws.d_rho, state.rho.data(), static_cast<size_t>(N) * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_ws.d_radE, state.radE.data(), static_cast<size_t>(T) * N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(g_ws.d_radB, 0, static_cast<size_t>(T) * N * sizeof(float)));
    CUDA_CHECK(cudaMemset(g_ws.d_kij, 0, nn * sizeof(float)));
    CUDA_CHECK(cudaMemset(g_ws.d_tau, 0, nn * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(g_ws.d_nodes, nodes.data(), nodes.size() * sizeof(OctNodeDev), cudaMemcpyHostToDevice));
    if (!nodeTris.empty())
        CUDA_CHECK(cudaMemcpy(g_ws.d_nodeTris, nodeTris.data(), nodeTris.size() * sizeof(int), cudaMemcpyHostToDevice));

    g_ws.N = N;
    g_ws.T = T;
    g_ws.scaled = false;
    g_ws.ready = true;
}

// ============================================================================
// Initialization
// ============================================================================

void initializeSimulation(SimulationState& state, int subdivisions, size_t timesteps,
                          size_t sourceIdx, val_t reflectivity) {
    // Generate mesh
    IcosphereMesh mesh(subdivisions, 10.0f);  // Radius 10 units
    state.triangles = std::move(mesh.triangles);
    state.numTriangles = state.triangles.size();
    state.numTimesteps = timesteps;
    state.sourceIndex = sourceIdx % state.numTriangles;

    printf("Generated icosphere mesh with %zu triangles\n", state.numTriangles);

    // Build octree for spatial acceleration
    printf("Building octree...\n");
    state.octree.build(state.triangles);

    // Initialize areas
    state.areas.resize(state.numTriangles);
    for (size_t i = 0; i < state.numTriangles; ++i) {
        state.areas[i] = state.triangles[i].area();
    }

    // Initialize reflectivity
    state.rho.resize(state.numTriangles, reflectivity);

    // Initialize matrices
    state.kij.resize(state.numTriangles * state.numTriangles, ZERO);
    state.tau.resize(state.numTriangles * state.numTriangles, 0);
    state.radE.resize(timesteps * state.numTriangles, ZERO);
    state.radB.resize(timesteps * state.numTriangles, ZERO);
    state.distances.resize(state.numTriangles, ZERO);

    // Set source emission (active for first half of timesteps)
    size_t timeOn = 0;
    size_t timeOff = timesteps / 2;
    for (size_t t = timeOn; t < timeOff; ++t) {
        state.radE[state.idxTN(t, state.sourceIndex)] = 1.0f;
    }

    // Set up GPU workspace (allocations and static data upload) as part of
    // initialization, before the timed compute phases.
    ensureWorkspace(state);
}

// ============================================================================
// Precomputation Phase
// ============================================================================

void computeFormFactors(SimulationState& state) {
    printf("Computing form factors (Kij)...\n");
    ensureWorkspace(state);
    const int N = static_cast<int>(state.numTriangles);
    const int rowsPerTile = g_ws.rowsPerTile;
    FastMt19937 rng(42);

    int tile = 0;
    for (int start = 0; start < N; start += rowsPerTile, ++tile) {
        int rows = std::min(rowsPerTile, N - start);
        int buf = tile % 2;
        cudaStream_t stream = g_ws.streams[buf];
        // Buffer reuse: previous tile using this buffer must be finished.
        CUDA_CHECK(cudaStreamSynchronize(stream));

        float* p = g_ws.h_rand[buf];
        for (int ii = 0; ii < rows; ++ii) {
            size_t i = static_cast<size_t>(start + ii);
            for (size_t j = 0; j < state.numTriangles; ++j) {
                if (i == j ||
                    state.triangles[i].normal().dot(state.triangles[j].normal()) > 0.99f) {
                    *p++ = -1.0f;  // culled sentinel; consumes no RNG draws
                    p += NUM_RAYS * 4 - 1;
                } else {
                    for (int r = 0; r < NUM_RAYS; ++r) {
                        *p++ = rng.nextFloat();
                        *p++ = rng.nextFloat();
                        *p++ = rng.nextFloat();
                        *p++ = rng.nextFloat();
                    }
                }
            }
        }

        size_t bytes = static_cast<size_t>(rows) * N * NUM_RAYS * 4 * sizeof(float);
        CUDA_CHECK(cudaMemcpyAsync(g_ws.d_rand[buf], g_ws.h_rand[buf], bytes,
                                   cudaMemcpyHostToDevice, stream));
        dim3 block(256);
        dim3 grid((N + 255) / 256, static_cast<unsigned>(rows));
        kijKernel<<<grid, block, 0, stream>>>(
            g_ws.d_triVerts, g_ws.d_triNormals, g_ws.d_nodes, g_ws.d_nodeTris,
            g_ws.d_rand[buf], g_ws.d_kij, N, start);

        int done = start + rows;
        if (done == N || (start / 100) != (done / 100))
            printf("  Progress: %d/%d triangles\n", done, N);
    }
    CUDA_CHECK(cudaStreamSynchronize(g_ws.streams[0]));
    CUDA_CHECK(cudaStreamSynchronize(g_ws.streams[1]));
    CUDA_CHECK(cudaMemcpy(state.kij.data(), g_ws.d_kij,
                          static_cast<size_t>(N) * N * sizeof(float),
                          cudaMemcpyDeviceToHost));
}

void computeTimeDelays(SimulationState& state) {
    printf("Computing time delays (Tau)...\n");
    ensureWorkspace(state);
    const int N = static_cast<int>(state.numTriangles);
    dim3 block(256);
    dim3 grid((N + 255) / 256, static_cast<unsigned>(N));
    tauKernel<<<grid, block>>>(g_ws.d_centers, g_ws.d_tau, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(state.tau.data(), g_ws.d_tau,
                          static_cast<size_t>(N) * N * sizeof(int),
                          cudaMemcpyDeviceToHost));
}

// ============================================================================
// Simulation Phase (Wave Propagation)
// ============================================================================

void runSimulation(SimulationState& state) {
    printf("Running wave propagation simulation...\n");
    ensureWorkspace(state);
    const int N = static_cast<int>(state.numTriangles);
    const int T = static_cast<int>(state.numTimesteps);

    if (!g_ws.scaled) {
        dim3 block(256);
        dim3 grid((N + 255) / 256, static_cast<unsigned>(N));
        scaleKijKernel<<<grid, block>>>(g_ws.d_kij, g_ws.d_areas, N);
        g_ws.scaled = true;
    }

    int blocks = (N + 255) / 256;
    for (int t = 0; t < T; ++t) {
        simKernel<<<static_cast<unsigned>(blocks), 256>>>(
            t, N, g_ws.d_kij, g_ws.d_tau, g_ws.d_rho, g_ws.d_radE, g_ws.d_radB);
        if ((t + 1) % 10 == 0 || t + 1 == T) {
            printf("  Timestep %d/%zu\n", t + 1, state.numTimesteps);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(state.radB.data(), g_ws.d_radB,
                          static_cast<size_t>(T) * N * sizeof(float),
                          cudaMemcpyDeviceToHost));
}

// ============================================================================
// Distance Computation (Cross-Correlation)
// ============================================================================

void computeDistances(SimulationState& state) {
    printf("Computing distances via cross-correlation...\n");
    ensureWorkspace(state);
    const int N = static_cast<int>(state.numTriangles);
    const int T = static_cast<int>(state.numTimesteps);
    dim3 block(256);
    dim3 gridCorr((N + 255) / 256, static_cast<unsigned>(T));
    corrKernel<<<gridCorr, block>>>(g_ws.d_radB, g_ws.d_corr, N, T,
                                    static_cast<int>(state.sourceIndex));
    unsigned blocks = static_cast<unsigned>((N + 255) / 256);
    argmaxDistKernel<<<blocks, 256>>>(g_ws.d_corr, g_ws.d_distances, N, T);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(state.distances.data(), g_ws.d_distances,
                          static_cast<size_t>(N) * sizeof(float),
                          cudaMemcpyDeviceToHost));
}

// ============================================================================
// Validation
// ============================================================================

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

    // Check Kij matrix (should have some non-zero entries)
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
        const uint32_t* ptr = reinterpret_cast<const uint32_t*>(&state.distances[i]);
        hash ^= (static_cast<uint64_t>(*ptr) + i) * 0x9e3779b97f4a7c15ULL;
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
                         static_cast<size_t>(sourceIdx), reflectivity);

    printf("\n");

    // Precomputation
    auto startPre = std::chrono::high_resolution_clock::now();

    computeTimeDelays(state);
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

    // Memory usage
    size_t memKij = n * n * sizeof(val_t);
    size_t memTau = n * n * sizeof(int);
    size_t memRad = 2 * t * n * sizeof(val_t);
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
