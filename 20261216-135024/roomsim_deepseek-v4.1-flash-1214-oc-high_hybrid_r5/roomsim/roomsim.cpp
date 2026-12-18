/**
 * Room Response Simulation Benchmark
 * 
 * Parallel hybrid MPI + OpenMP + CUDA implementation of a room impulse
 * response simulation using radiosity-based wave propagation. It models how
 * sound/light waves propagate between surfaces in a room by computing:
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
#include <cfloat>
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

static int g_rank = 0;
static int g_size = 1;

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,    \
                    cudaGetErrorString(err__));                                 \
            MPI_Abort(MPI_COMM_WORLD, 1);                                       \
        }                                                                       \
    } while (0)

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
        if (std::abs(d.x * c.y - d.y * c.z) > halfExtent.x * ad.y + halfExtent.y * ad.x + EPSILON) return false;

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

// Bit-exact reimplementation of std::mt19937 + std::uniform_real_distribution<float>
// so that distributed/GPU execution reproduces the sequential random stream.
struct MTState {
    uint32_t x[624];
    uint32_t p;

    void seed(uint32_t s) {
        x[0] = s;
        for (int i = 1; i < 624; ++i) {
            uint32_t v = x[i - 1];
            v ^= v >> 30;
            v *= 1812433253u;
            v += static_cast<uint32_t>(i);
            x[i] = v;
        }
        p = 624;
    }

    void twist() {
        constexpr uint32_t upper = 0x80000000u;
        constexpr uint32_t lower = 0x7fffffffu;
        constexpr uint32_t a = 0x9908b0dfu;
        for (int k = 0; k < 227; ++k) {
            uint32_t y = (x[k] & upper) | (x[k + 1] & lower);
            x[k] = x[k + 397] ^ (y >> 1) ^ ((y & 1u) ? a : 0u);
        }
        for (int k = 227; k < 623; ++k) {
            uint32_t y = (x[k] & upper) | (x[k + 1] & lower);
            x[k] = x[k - 227] ^ (y >> 1) ^ ((y & 1u) ? a : 0u);
        }
        uint32_t y = (x[623] & upper) | (x[0] & lower);
        x[623] = x[396] ^ (y >> 1) ^ ((y & 1u) ? a : 0u);
        p = 0;
    }

    uint32_t next_u32() {
        if (p >= 624) twist();
        uint32_t z = x[p++];
        z ^= (z >> 11) & 0xffffffffu;
        z ^= (z << 7) & 0x9d2c5680u;
        z ^= (z << 15) & 0xefc60000u;
        z ^= z >> 18;
        return z;
    }

    val_t next_float() {
        uint32_t u = next_u32();
        val_t ret = static_cast<val_t>(u) / 4294967296.0f;
        if (ret >= 1.0f) {
            ret = std::nextafter(1.0f, 0.0f);
        }
        return ret;
    }

    void skip(uint64_t z) {
        while (z > static_cast<uint64_t>(624 - p)) {
            z -= static_cast<uint64_t>(624 - p);
            twist();
        }
        p += static_cast<uint32_t>(z);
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
// CUDA Device Data Structures and Kernels
// ============================================================================

struct DVec3 {
    float x, y, z;

    __device__ __forceinline__ DVec3 operator+(const DVec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    __device__ __forceinline__ DVec3 operator-(const DVec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    __device__ __forceinline__ DVec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    __device__ __forceinline__ DVec3 operator/(float s) const { return {x / s, y / s, z / s}; }
    __device__ __forceinline__ DVec3 operator-() const { return {-x, -y, -z}; }

    __device__ __forceinline__ float dot(const DVec3& o) const { return x * o.x + y * o.y + z * o.z; }
    __device__ __forceinline__ DVec3 cross(const DVec3& o) const {
        return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
    }
    __device__ __forceinline__ float squaredNorm() const { return x * x + y * y + z * z; }
    __device__ __forceinline__ float norm() const { return sqrtf(squaredNorm()); }
};

struct DTri {
    DVec3 a, b, c, n;
};

struct DeviceNode {
    float cx, cy, cz;
    float hx, hy, hz;
    int child[8];
    int triOffset;
    int triCount;
    int pad;
};

__device__ __forceinline__ float d_cosPhi(const DVec3& v, const DVec3& normal) {
    float vNorm = v.norm();
    if (vNorm <= EPSILON) return ZERO;
    float d = v.dot(normal) / vNorm;
    return d < ZERO ? ZERO : d;
}

__device__ __forceinline__ DVec3 d_randomPointInTriangle(const DTri& t, float u, float v) {
    if (u + v > 1.0f) {
        u = 1.0f - u;
        v = 1.0f - v;
    }
    DVec3 ab = t.b - t.a;
    DVec3 ac = t.c - t.a;
    return t.a + ab * u + ac * v;
}

__device__ __forceinline__ float d_rayTriangleIntersect(const DVec3& orig, const DVec3& dir,
                                                        const DVec3& v0, const DVec3& v1, const DVec3& v2) {
    DVec3 e1 = v1 - v0;
    DVec3 e2 = v2 - v0;
    DVec3 pvec = dir.cross(e2);
    float det = e1.dot(pvec);

    if (fabsf(det) < EPSILON) return FLT_MAX;

    float invDet = 1.0f / det;
    DVec3 tvec = orig - v0;
    float u = tvec.dot(pvec) * invDet;
    if (u < 0.0f || u > 1.0f) return FLT_MAX;

    DVec3 qvec = tvec.cross(e1);
    float v = dir.dot(qvec) * invDet;
    if (v < 0.0f || u + v > 1.0f) return FLT_MAX;

    return e2.dot(qvec) * invDet;
}

__device__ __forceinline__ bool d_rayIntersectsBox(const DeviceNode& node, const DVec3& p1, const DVec3& p2) {
    DVec3 d = (p2 - p1) * 0.5f;
    DVec3 c = p1 + d - DVec3{node.cx, node.cy, node.cz};
    DVec3 ad = {fabsf(d.x), fabsf(d.y), fabsf(d.z)};

    if (fabsf(c.x) > node.hx + ad.x) return false;
    if (fabsf(c.y) > node.hy + ad.y) return false;
    if (fabsf(c.z) > node.hz + ad.z) return false;

    if (fabsf(d.y * c.z - d.z * c.y) > node.hy * ad.z + node.hz * ad.y + EPSILON) return false;
    if (fabsf(d.z * c.x - d.x * c.z) > node.hz * ad.x + node.hx * ad.z + EPSILON) return false;
    if (fabsf(d.x * c.y - d.y * c.x) > node.hx * ad.y + node.hy * ad.x + EPSILON) return false;

    return true;
}

__device__ bool d_applyToTris(const DVec3& p1, const DVec3& p2,
                              const DVec3& dirNorm, float rayLen,
                              int srcIdx, int dstIdx,
                              const DeviceNode* nodes, const DTri* tris, const int* triIdx) {
    int stack[128];
    int sp = 0;
    stack[sp++] = 0;

    while (sp > 0) {
        int nodeIdx = stack[--sp];
        const DeviceNode& node = nodes[nodeIdx];
        if (node.triCount > 0) {
            int off = node.triOffset;
            int cnt = node.triCount;
            for (int k = 0; k < cnt; ++k) {
                int idx = triIdx[off + k];
                if (idx == srcIdx || idx == dstIdx) continue;
                const DTri& tri = tris[idx];
                float dist = d_rayTriangleIntersect(p1, dirNorm, tri.a, tri.b, tri.c);
                if (dist > EPSILON && dist < rayLen - EPSILON) return true;
            }
            continue;
        }

        for (int i = 7; i >= 0; --i) {
            int c = node.child[i];
            if (c >= 0 && d_rayIntersectsBox(nodes[c], p1, p2)) {
                stack[sp++] = c;
            }
        }
    }
    return false;
}

__device__ __forceinline__ bool d_isRayBlocked(const DVec3& from, const DVec3& to,
                                               const DeviceNode* nodes, const DTri* tris, const int* triIdx,
                                               int srcIdx, int dstIdx) {
    DVec3 dir = to - from;
    float rayLen = dir.norm();
    if (rayLen < EPSILON) return true;
    DVec3 dirNorm = dir / rayLen;
    return d_applyToTris(from, to, dirNorm, rayLen, srcIdx, dstIdx, nodes, tris, triIdx);
}

__device__ float d_computeKij(int idxI, int idxJ, int pairIdx, int numPairs,
                              const DTri* tris, const DeviceNode* nodes, const int* triIdx,
                              const float* rngBuf) {
    const DTri& triI = tris[idxI];
    const DTri& triJ = tris[idxJ];

    float kij = ZERO;
    for (int r = 0; r < NUM_RAYS; ++r) {
        int base = 4 * r;
        float uI = rngBuf[(base + 0) * numPairs + pairIdx];
        float vI = rngBuf[(base + 1) * numPairs + pairIdx];
        float uJ = rngBuf[(base + 2) * numPairs + pairIdx];
        float vJ = rngBuf[(base + 3) * numPairs + pairIdx];

        DVec3 pI = d_randomPointInTriangle(triI, uI, vI);
        DVec3 pJ = d_randomPointInTriangle(triJ, uJ, vJ);

        if (d_isRayBlocked(pI, pJ, nodes, tris, triIdx, idxI, idxJ)) continue;

        DVec3 v = pJ - pI;
        float distSqr = v.squaredNorm();
        if (distSqr < EPSILON) continue;

        float cosPhiI = d_cosPhi(v, triI.n);
        float cosPhiJ = d_cosPhi(-v, triJ.n);

        if (cosPhiI <= ZERO || cosPhiJ <= ZERO) continue;

        kij += (cosPhiI * cosPhiJ) / (PI * distSqr);
    }
    return kij * INV_NUM_RAYS;
}

__global__ void formFactorKernel(const DTri* tris, const DeviceNode* nodes, const int* triIdx,
                                 const float* rngBuf, const unsigned char* active,
                                 float* kijOut,
                                 int N, int numPairs, int tileRows, int localRowBase, int rowStart) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int lr = blockIdx.y;
    if (j >= N || lr >= tileRows) return;

    int localRow = localRowBase + lr;
    int pairIdx = lr * N + j;
    int idxI = rowStart + localRow;
    int idxJ = j;

    if (!active[pairIdx] || idxI == idxJ) {
        kijOut[static_cast<size_t>(localRow) * N + j] = ZERO;
        return;
    }

    kijOut[static_cast<size_t>(localRow) * N + j] =
        d_computeKij(idxI, idxJ, pairIdx, numPairs, tris, nodes, triIdx, rngBuf);
}

__global__ void radiosityKernel(const float* kij, const int* tau,
                                const float* areas, const float* rho,
                                float* radB,
                                int N, int localRows, int rowStart,
                                int t, int numTimesteps, int sourceIndex) {
    int r = blockIdx.x;
    if (r >= localRows) return;
    int i = rowStart + r;

    float sum = ZERO;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        if (i == j) continue;
        int tij = tau[static_cast<size_t>(r) * N + j];
        if (t < tij) continue;
        float k = kij[static_cast<size_t>(r) * N + j];
        if (k <= ZERO) continue;
        int srcTime = t - tij;
        float radJ = radB[static_cast<size_t>(srcTime) * N + j];
        if (radJ <= ZERO) continue;
        float ka = k * areas[j];
        sum += (ka < ONE ? ka : ONE) * radJ;
    }

    __shared__ float sdata[256];
    sdata[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sdata[threadIdx.x] += sdata[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float emission = (i == sourceIndex && t < numTimesteps / 2) ? ONE : ZERO;
        radB[static_cast<size_t>(t) * N + i] = rho[i] * sdata[0] + emission;
    }
}

// Flatten octree into device-friendly node array
struct FlatOctree {
    std::vector<DeviceNode> nodes;
    std::vector<int> triIndices;
};

int flattenOctreeNode(const Octree& node, FlatOctree& flat) {
    int id = static_cast<int>(flat.nodes.size());
    flat.nodes.push_back(DeviceNode{});

    flat.nodes[id].cx = node.center.x;
    flat.nodes[id].cy = node.center.y;
    flat.nodes[id].cz = node.center.z;
    flat.nodes[id].hx = node.halfExtent.x;
    flat.nodes[id].hy = node.halfExtent.y;
    flat.nodes[id].hz = node.halfExtent.z;
    for (int i = 0; i < 8; ++i) flat.nodes[id].child[i] = -1;
    flat.nodes[id].triOffset = 0;
    flat.nodes[id].triCount = 0;
    flat.nodes[id].pad = 0;

    if (!node.triangleIndices.empty()) {
        flat.nodes[id].triOffset = static_cast<int>(flat.triIndices.size());
        flat.nodes[id].triCount = static_cast<int>(node.triangleIndices.size());
        for (size_t idx : node.triangleIndices) {
            flat.triIndices.push_back(static_cast<int>(idx));
        }
    } else {
        for (int i = 0; i < 8; ++i) {
            if (node.children[i]) {
                int cid = flattenOctreeNode(*node.children[i], flat);
                flat.nodes[id].child[i] = cid;
            }
        }
    }
    return id;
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
    std::vector<val_t> kij;         // Local form factor rows (localRows x N, row-major)
    std::vector<int> tau;           // Local time delays (localRows x N, row-major)
    std::vector<val_t> radE;        // Emission radiosity (T x N matrix)
    std::vector<val_t> radB;        // Reflected radiosity (T x N matrix)
    std::vector<val_t> distances;   // Computed distances from source

    Octree octree;                  // Spatial acceleration structure

    size_t sourceIndex;

    // MPI row decomposition
    size_t rowStart = 0;
    size_t localRows = 0;
    std::vector<int> rowCounts;
    std::vector<int> rowDispls;

    size_t idx2d(size_t i, size_t j) const { return i * numTriangles + j; }
    size_t idxTN(size_t t, size_t n) const { return t * numTriangles + n; }
    size_t idxLocal(size_t localRow, size_t j) const { return localRow * numTriangles + j; }
};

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

    if (g_rank == 0) {
        printf("Generated icosphere mesh with %zu triangles\n", state.numTriangles);
        printf("Building octree...\n");
    }
    state.octree.build(state.triangles);

    // Row decomposition across MPI ranks
    state.rowCounts.resize(g_size);
    state.rowDispls.resize(g_size);
    size_t base = state.numTriangles / static_cast<size_t>(g_size);
    size_t rem = state.numTriangles % static_cast<size_t>(g_size);
    size_t offset = 0;
    for (int r = 0; r < g_size; ++r) {
        size_t cnt = base + (static_cast<size_t>(r) < rem ? 1 : 0);
        state.rowDispls[r] = static_cast<int>(offset);
        state.rowCounts[r] = static_cast<int>(cnt);
        offset += cnt;
    }
    state.rowStart = static_cast<size_t>(state.rowDispls[g_rank]);
    state.localRows = static_cast<size_t>(state.rowCounts[g_rank]);

    // Initialize areas
    state.areas.resize(state.numTriangles);
    for (size_t i = 0; i < state.numTriangles; ++i) {
        state.areas[i] = state.triangles[i].area();
    }

    // Initialize reflectivity
    state.rho.resize(state.numTriangles, reflectivity);

    // Initialize matrices
    state.kij.resize(state.localRows * state.numTriangles, ZERO);
    state.tau.resize(state.localRows * state.numTriangles, 0);
    state.radE.resize(timesteps * state.numTriangles, ZERO);
    state.radB.resize(timesteps * state.numTriangles, ZERO);
    state.distances.resize(state.numTriangles, ZERO);

    // Set source emission (active for first half of timesteps)
    size_t timeOn = 0;
    size_t timeOff = timesteps / 2;
    for (size_t t = timeOn; t < timeOff; ++t) {
        state.radE[state.idxTN(t, state.sourceIndex)] = 1.0f;
    }
}

// ============================================================================
// Precomputation Phase
// ============================================================================

void generateTileRng(std::vector<val_t>& rngBuf, std::vector<unsigned char>& activeBuf,
                     const std::vector<MTState>& rowStates,
                     const std::vector<Triangle>& triangles,
                     size_t rowStart, int lr0, int tileRows, int N) {
    int numPairs = tileRows * N;
    #pragma omp parallel for schedule(static)
    for (int lr = 0; lr < tileRows; ++lr) {
        size_t globalRow = rowStart + static_cast<size_t>(lr0 + lr);
        MTState rng = rowStates[globalRow];
        const Triangle& triI = triangles[globalRow];
        int base = lr * N;
        for (int j = 0; j < N; ++j) {
            int p = base + j;
            if (static_cast<size_t>(j) == globalRow ||
                triI.normal().dot(triangles[j].normal()) > 0.99f) {
                activeBuf[p] = 0;
                continue;
            }
            activeBuf[p] = 1;
            for (int d = 0; d < 2 * 2 * NUM_RAYS; ++d) {
                rngBuf[static_cast<size_t>(d) * numPairs + p] = rng.next_float();
            }
        }
    }
}

void computeFormFactors(SimulationState& state) {
    if (g_rank == 0) {
        printf("Computing form factors (Kij)...\n");
    }

    const size_t N = state.numTriangles;
    const int localRows = static_cast<int>(state.localRows);

    // Precompute per-row RNG states matching the original sequential stream
    std::vector<MTState> rowStates(N);
    if (g_rank == 0) {
        std::vector<int> activeCount(N, 0);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < N; ++i) {
            const Triangle& triI = state.triangles[i];
            int cnt = 0;
            for (size_t j = 0; j < N; ++j) {
                if (i == j) continue;
                if (triI.normal().dot(state.triangles[j].normal()) > 0.99f) continue;
                ++cnt;
            }
            activeCount[i] = cnt;
        }
        MTState rng;
        rng.seed(42);
        for (size_t i = 0; i < N; ++i) {
            rowStates[i] = rng;
            rng.skip(static_cast<uint64_t>(activeCount[i]) * 4ULL * NUM_RAYS);
        }
    }
    MPI_Bcast(rowStates.data(), static_cast<int>(N * sizeof(MTState)), MPI_BYTE, 0, MPI_COMM_WORLD);

    if (localRows == 0) {
        return;
    }

    // Prepare device geometry and flattened octree
    std::vector<DTri> hostTris(N);
    for (size_t i = 0; i < N; ++i) {
        const Triangle& t = state.triangles[i];
        hostTris[i].a = {t.a.x, t.a.y, t.a.z};
        hostTris[i].b = {t.b.x, t.b.y, t.b.z};
        hostTris[i].c = {t.c.x, t.c.y, t.c.z};
        hostTris[i].n = {t._normal.x, t._normal.y, t._normal.z};
    }

    FlatOctree flat;
    flattenOctreeNode(state.octree, flat);

    DTri* d_tris = nullptr;
    DeviceNode* d_nodes = nullptr;
    int* d_triIdx = nullptr;
    float* d_kij = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tris, hostTris.size() * sizeof(DTri)));
    CUDA_CHECK(cudaMemcpy(d_tris, hostTris.data(), hostTris.size() * sizeof(DTri), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_nodes, flat.nodes.size() * sizeof(DeviceNode)));
    CUDA_CHECK(cudaMemcpy(d_nodes, flat.nodes.data(), flat.nodes.size() * sizeof(DeviceNode), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_triIdx, std::max<size_t>(1, flat.triIndices.size()) * sizeof(int)));
    if (!flat.triIndices.empty()) {
        CUDA_CHECK(cudaMemcpy(d_triIdx, flat.triIndices.data(), flat.triIndices.size() * sizeof(int), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMalloc(&d_kij, static_cast<size_t>(localRows) * N * sizeof(float)));

    // Tile over local rows so RNG buffer stays bounded
    const long long targetPairs = 131072;
    int tileRows = static_cast<int>(std::max<long long>(1, std::min<long long>(localRows, targetPairs / static_cast<long long>(N))));
    long long maxPairs = static_cast<long long>(tileRows) * static_cast<long long>(N);

    std::vector<val_t> h_rng(static_cast<size_t>(maxPairs) * 4ULL * NUM_RAYS);
    std::vector<unsigned char> h_active(static_cast<size_t>(maxPairs));
    float* d_rng = nullptr;
    unsigned char* d_active = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rng, h_rng.size() * sizeof(val_t)));
    CUDA_CHECK(cudaMalloc(&d_active, h_active.size() * sizeof(unsigned char)));

    for (int lr0 = 0; lr0 < localRows; lr0 += tileRows) {
        int rowsThisTile = std::min(tileRows, localRows - lr0);
        int numPairs = rowsThisTile * static_cast<int>(N);

        generateTileRng(h_rng, h_active, rowStates, state.triangles,
                        state.rowStart, lr0, rowsThisTile, static_cast<int>(N));

        size_t rngCount = static_cast<size_t>(numPairs) * 4ULL * NUM_RAYS;
        CUDA_CHECK(cudaMemcpy(d_rng, h_rng.data(), rngCount * sizeof(val_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_active, h_active.data(), static_cast<size_t>(numPairs) * sizeof(unsigned char), cudaMemcpyHostToDevice));

        dim3 block(256);
        dim3 grid((static_cast<unsigned int>(N) + block.x - 1) / block.x,
                  static_cast<unsigned int>(rowsThisTile));
        formFactorKernel<<<grid, block>>>(d_tris, d_nodes, d_triIdx,
                                          d_rng, d_active, d_kij,
                                          static_cast<int>(N), numPairs, rowsThisTile, lr0,
                                          static_cast<int>(state.rowStart));
        CUDA_CHECK(cudaGetLastError());
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(state.kij.data(), d_kij,
                          static_cast<size_t>(localRows) * N * sizeof(float),
                          cudaMemcpyDeviceToHost));

    cudaFree(d_tris);
    cudaFree(d_nodes);
    cudaFree(d_triIdx);
    cudaFree(d_kij);
    cudaFree(d_rng);
    cudaFree(d_active);

    if (g_rank == 0) {
        printf("  Progress: %zu/%zu triangles\n", state.numTriangles, state.numTriangles);
    }
}

void computeTimeDelays(SimulationState& state) {
    if (g_rank == 0) {
        printf("Computing time delays (Tau)...\n");
    }

    const size_t N = state.numTriangles;
    std::vector<Vec3> centers(N);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; ++i) {
        centers[i] = state.triangles[i].center();
    }

    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < state.localRows; ++r) {
        size_t i = state.rowStart + r;
        for (size_t j = 0; j < N; ++j) {
            if (i == j) continue;
            val_t dist = (centers[i] - centers[j]).norm();
            state.tau[state.idxLocal(r, j)] = static_cast<int>(std::ceil(dist * INV_WAVE_SPEED));
        }
    }
}

// ============================================================================
// Simulation Phase (Wave Propagation)
// ============================================================================

void runSimulation(SimulationState& state) {
    if (g_rank == 0) {
        printf("Running wave propagation simulation...\n");
    }

    const size_t N = state.numTriangles;
    const size_t T = state.numTimesteps;
    const int localRows = static_cast<int>(state.localRows);

    float* d_kij = nullptr;
    int* d_tau = nullptr;
    float* d_areas = nullptr;
    float* d_rho = nullptr;
    float* d_radB = nullptr;

    CUDA_CHECK(cudaMalloc(&d_kij, std::max<size_t>(1, state.kij.size()) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tau, std::max<size_t>(1, state.tau.size()) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_areas, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rho, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_radB, std::max<size_t>(1, T * N) * sizeof(float)));

    if (!state.kij.empty()) {
        CUDA_CHECK(cudaMemcpy(d_kij, state.kij.data(), state.kij.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    if (!state.tau.empty()) {
        CUDA_CHECK(cudaMemcpy(d_tau, state.tau.data(), state.tau.size() * sizeof(int), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(d_areas, state.areas.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rho, state.rho.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_radB, 0, std::max<size_t>(1, T * N) * sizeof(float)));

    std::vector<val_t> h_send(localRows > 0 ? localRows : 1);

    for (size_t t = 0; t < T; ++t) {
        if (localRows > 0) {
            radiosityKernel<<<localRows, 256>>>(d_kij, d_tau, d_areas, d_rho, d_radB,
                                                static_cast<int>(N), localRows,
                                                static_cast<int>(state.rowStart),
                                                static_cast<int>(t), static_cast<int>(T),
                                                static_cast<int>(state.sourceIndex));
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(h_send.data(), d_radB + t * N + state.rowStart,
                                  static_cast<size_t>(localRows) * sizeof(float),
                                  cudaMemcpyDeviceToHost));
        }

        val_t* rowPtr = state.radB.data() + t * N;
        if (localRows > 0) {
            memcpy(rowPtr + state.rowStart, h_send.data(), static_cast<size_t>(localRows) * sizeof(float));
        }
        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, rowPtr,
                       state.rowCounts.data(), state.rowDispls.data(), MPI_FLOAT,
                       MPI_COMM_WORLD);

        CUDA_CHECK(cudaMemcpy(d_radB + t * N, rowPtr, N * sizeof(float), cudaMemcpyHostToDevice));

        if (g_rank == 0 && (((t + 1) % 10 == 0) || t + 1 == T)) {
            printf("  Timestep %zu/%zu\n", t + 1, T);
        }
    }

    cudaFree(d_kij);
    cudaFree(d_tau);
    cudaFree(d_areas);
    cudaFree(d_rho);
    cudaFree(d_radB);
}

// ============================================================================
// Distance Computation (Cross-Correlation)
// ============================================================================

void computeDistances(SimulationState& state) {
    if (g_rank == 0) {
        printf("Computing distances via cross-correlation...\n");
    }

    const size_t N = state.numTriangles;
    const size_t T = state.numTimesteps;
    const size_t src = state.sourceIndex;
    std::vector<val_t> localDist(state.localRows, ZERO);

    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < state.localRows; ++r) {
        size_t i = state.rowStart + r;
        val_t maxCorr = ZERO;
        int bestT = 0;

        // Discrete cross-correlation to find time delay
        for (size_t t = 0; t < T; ++t) {
            val_t sum = ZERO;

            for (size_t tt = t; tt < T; ++tt) {
                val_t pB = state.radB[state.idxTN(tt, i)];
                val_t pS = state.radB[state.idxTN(tt - t, src)];
                sum += pS * pB;
            }

            if (sum > maxCorr) {
                maxCorr = sum;
                bestT = static_cast<int>(t);
            }
        }

        localDist[r] = WAVE_SPEED * static_cast<val_t>(bestT);
    }

    MPI_Allgatherv(localDist.empty() ? nullptr : localDist.data(),
                   static_cast<int>(state.localRows), MPI_FLOAT,
                   state.distances.data(), state.rowCounts.data(), state.rowDispls.data(),
                   MPI_FLOAT, MPI_COMM_WORLD);
}

// ============================================================================
// Validation
// ============================================================================

bool validateResults(const SimulationState& state, long long nonZeroKij) {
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
    printf("  Non-zero form factors: %lld/%zu (%.2f%%)\n",
           nonZeroKij, state.numTriangles * state.numTriangles,
           100.0f * static_cast<val_t>(nonZeroKij) / static_cast<val_t>(state.numTriangles * state.numTriangles));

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
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &g_size);

    // Assign one GPU per process on each shared-memory node when possible
    int localRank = g_rank;
    MPI_Comm nodeComm = MPI_COMM_NULL;
    if (MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &nodeComm) == MPI_SUCCESS) {
        MPI_Comm_rank(nodeComm, &localRank);
        MPI_Comm_free(&nodeComm);
    }
    int deviceCount = 0;
    if (cudaGetDeviceCount(&deviceCount) == cudaSuccess && deviceCount > 0) {
        CUDA_CHECK(cudaSetDevice(localRank % deviceCount));
    }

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
            if (g_rank == 0) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (g_rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    int subdivisions = getSubdivisionsForTriangleCount(targetTriangles);

    if (g_rank == 0) {
        printf("Room Response Simulation Benchmark\n");
        printf("===================================\n");
        printf("Target triangles: %d (using %d subdivisions)\n", targetTriangles, subdivisions);
        printf("Timesteps: %d\n", timesteps);
        printf("Source triangle: %d\n", sourceIdx);
        printf("Reflectivity: %.2f\n", reflectivity);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("\n");
    }

    // Initialize
    SimulationState state;
    initializeSimulation(state, subdivisions, static_cast<size_t>(timesteps),
                         static_cast<size_t>(sourceIdx), reflectivity);

    if (g_rank == 0) {
        printf("\n");
    }

    // Precomputation
    MPI_Barrier(MPI_COMM_WORLD);
    auto startPre = std::chrono::high_resolution_clock::now();

    computeTimeDelays(state);
    computeFormFactors(state);

    MPI_Barrier(MPI_COMM_WORLD);
    auto endPre = std::chrono::high_resolution_clock::now();
    auto preDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endPre - startPre).count();
    MPI_Allreduce(MPI_IN_PLACE, &preDuration, 1, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);

    if (g_rank == 0) {
        printf("Precomputation time: %ld ms\n", preDuration);
        printf("\n");
    }

    // Simulation
    MPI_Barrier(MPI_COMM_WORLD);
    auto startSim = std::chrono::high_resolution_clock::now();

    runSimulation(state);

    MPI_Barrier(MPI_COMM_WORLD);
    auto endSim = std::chrono::high_resolution_clock::now();
    auto simDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endSim - startSim).count();
    MPI_Allreduce(MPI_IN_PLACE, &simDuration, 1, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);

    if (g_rank == 0) {
        printf("Simulation time: %ld ms\n", simDuration);
        printf("\n");
    }

    // Distance computation
    MPI_Barrier(MPI_COMM_WORLD);
    auto startDist = std::chrono::high_resolution_clock::now();

    computeDistances(state);

    MPI_Barrier(MPI_COMM_WORLD);
    auto endDist = std::chrono::high_resolution_clock::now();
    auto distDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endDist - startDist).count();
    MPI_Allreduce(MPI_IN_PLACE, &distDuration, 1, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);

    if (g_rank == 0) {
        printf("Distance computation time: %ld ms\n", distDuration);
        printf("\n");
    }

    // Count non-zero form factors across ranks
    long long localNonZeroKij = 0;
    #pragma omp parallel for reduction(+:localNonZeroKij) schedule(static)
    for (size_t i = 0; i < state.kij.size(); ++i) {
        if (state.kij[i] > EPSILON) localNonZeroKij++;
    }
    long long globalNonZeroKij = 0;
    MPI_Allreduce(&localNonZeroKij, &globalNonZeroKij, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

    if (g_rank == 0) {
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
            if (!validateResults(state, globalNonZeroKij)) {
                MPI_Finalize();
                return 1;
            }
        }
    }

    MPI_Finalize();
    return 0;
}
