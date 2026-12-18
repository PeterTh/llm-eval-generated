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
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <vector>

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>

#include "../common/results_output.hpp"

static int g_rank = 0;
static int g_size = 1;

static inline void getRowRange(size_t n, int rank, int size, size_t& start, size_t& end) {
    start = (n * static_cast<size_t>(rank)) / static_cast<size_t>(size);
    end = (n * static_cast<size_t>(rank + 1)) / static_cast<size_t>(size);
}

static inline void makeGatherParams(size_t n, int size, std::vector<int>& counts,
                                    std::vector<int>& displs) {
    counts.resize(size);
    displs.resize(size);
    for (int r = 0; r < size; ++r) {
        size_t s, e;
        getRowRange(n, r, size, s, e);
        displs[r] = static_cast<int>(s);
        counts[r] = static_cast<int>(e - s);
    }
}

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
// CUDA Device Structures and Kernels (Form Factor Ray Tracing)
// ============================================================================

struct DVec3 {
    float x, y, z;
};

struct DTri {
    DVec3 a, b, c, n;
};

struct DNode {
    int child[8];
    int triOffset;
    int triCount;
    DVec3 center;
    DVec3 half;
};

__host__ __device__ inline DVec3 dAdd(const DVec3& a, const DVec3& b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
__host__ __device__ inline DVec3 dSub(const DVec3& a, const DVec3& b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
__host__ __device__ inline DVec3 dMul(const DVec3& a, float s) {
    return {a.x * s, a.y * s, a.z * s};
}
__host__ __device__ inline DVec3 dDiv(const DVec3& a, float s) {
    return {a.x / s, a.y / s, a.z / s};
}
__host__ __device__ inline float dDot(const DVec3& a, const DVec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__host__ __device__ inline DVec3 dCross(const DVec3& a, const DVec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
__host__ __device__ inline float dSqNorm(const DVec3& a) {
    return a.x * a.x + a.y * a.y + a.z * a.z;
}

__device__ inline bool dRayIntersectsBox(const DNode& node, const DVec3& p1, const DVec3& p2) {
    DVec3 d = dMul(dSub(p2, p1), 0.5f);
    DVec3 c = dSub(dAdd(p1, d), node.center);
    DVec3 ad = {fabsf(d.x), fabsf(d.y), fabsf(d.z)};

    if (fabsf(c.x) > node.half.x + ad.x) return false;
    if (fabsf(c.y) > node.half.y + ad.y) return false;
    if (fabsf(c.z) > node.half.z + ad.z) return false;

    if (fabsf(d.y * c.z - d.z * c.y) > node.half.y * ad.z + node.half.z * ad.y + EPSILON) return false;
    if (fabsf(d.z * c.x - d.x * c.z) > node.half.z * ad.x + node.half.x * ad.z + EPSILON) return false;
    if (fabsf(d.x * c.y - d.y * c.x) > node.half.x * ad.y + node.half.y * ad.x + EPSILON) return false;
    return true;
}

__device__ inline float dRayTriangleIntersect(const DVec3& orig, const DVec3& dir,
                                               const DVec3& v0, const DVec3& v1, const DVec3& v2) {
    DVec3 e1 = dSub(v1, v0);
    DVec3 e2 = dSub(v2, v0);
    DVec3 pvec = dCross(dir, e2);
    float det = dDot(e1, pvec);

    if (fabsf(det) < EPSILON) return 3.402823466e+38f;

    float invDet = 1.0f / det;
    DVec3 tvec = dSub(orig, v0);
    float u = dDot(tvec, pvec) * invDet;
    if (u < 0.0f || u > 1.0f) return 3.402823466e+38f;

    DVec3 qvec = dCross(tvec, e1);
    float v = dDot(dir, qvec) * invDet;
    if (v < 0.0f || u + v > 1.0f) return 3.402823466e+38f;

    return dDot(e2, qvec) * invDet;
}

__device__ inline bool dIsRayBlocked(const DVec3& from, const DVec3& to,
                                     const DNode* nodes, const uint32_t* leafTris,
                                     const DTri* tris, uint32_t srcTriIdx, uint32_t dstTriIdx) {
    DVec3 dir = dSub(to, from);
    float rayLen2 = dSqNorm(dir);
    if (rayLen2 < EPSILON * EPSILON) return true;
    float rayLen = sqrtf(rayLen2);
    DVec3 dirNorm = dDiv(dir, rayLen);

    int stack[64];
    int sp = 0;
    stack[sp++] = 0;

    while (sp > 0) {
        int ni = stack[--sp];
        const DNode& node = nodes[ni];
        if (node.triCount > 0) {
            for (int k = 0; k < node.triCount; ++k) {
                uint32_t idx = leafTris[node.triOffset + k];
                if (idx == srcTriIdx || idx == dstTriIdx) continue;
                const DTri& tri = tris[idx];
                float dist = dRayTriangleIntersect(from, dirNorm, tri.a, tri.b, tri.c);
                if (dist > EPSILON && dist < rayLen - EPSILON) return true;
            }
        } else {
            for (int c = 0; c < 8; ++c) {
                int ci = node.child[c];
                if (ci >= 0 && dRayIntersectsBox(nodes[ci], from, to)) {
                    if (sp < 64) stack[sp++] = ci;
                }
            }
        }
    }
    return false;
}

__device__ inline uint64_t dSplitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ inline float dUniform01(uint64_t& state) {
    state = dSplitmix64(state);
    uint32_t v = static_cast<uint32_t>(state >> 40);
    return static_cast<float>(v) * (1.0f / 16777216.0f);
}

__device__ inline DVec3 dRandomPointInTriangle(const DTri& t, float u, float v) {
    if (u + v > 1.0f) {
        u = 1.0f - u;
        v = 1.0f - v;
    }
    DVec3 ab = dSub(t.b, t.a);
    DVec3 ac = dSub(t.c, t.a);
    return dAdd(t.a, dAdd(dMul(ab, u), dMul(ac, v)));
}

__device__ inline float dCosPhi(const DVec3& v, const DVec3& normal) {
    float vNorm = sqrtf(dSqNorm(v));
    if (vNorm <= EPSILON) return 0.0f;
    float d = dDot(v, normal) / vNorm;
    return d > 0.0f ? d : 0.0f;
}

// One thread per (triangle pair, ray). Each group of 16 consecutive lanes
// cooperates on one (i, j) pair and performs a deterministic lane reduction.
__global__ void computeKijKernel(const DTri* __restrict__ tris,
                                 const DNode* __restrict__ nodes,
                                 const uint32_t* __restrict__ leafTris,
                                 float* __restrict__ outKij,
                                 uint32_t numTriangles,
                                 size_t rowStart,
                                 size_t numLocalRows) {
    size_t totalThreads = numLocalRows * static_cast<size_t>(numTriangles) * NUM_RAYS;
    size_t gtid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gtid >= totalThreads) return;

    size_t pairIdx = gtid / NUM_RAYS;
    int r = static_cast<int>(gtid % NUM_RAYS);
    uint32_t i = static_cast<uint32_t>(rowStart + pairIdx / numTriangles);
    uint32_t j = static_cast<uint32_t>(pairIdx % numTriangles);

    float contribution = 0.0f;

    bool active = (i != j);
    if (active) {
        const DTri& triI = tris[i];
        const DTri& triJ = tris[j];
        if (dDot(triI.n, triJ.n) > 0.99f) active = false;

        if (active) {
            uint64_t pairKey = static_cast<uint64_t>(i) * static_cast<uint64_t>(numTriangles)
                             + static_cast<uint64_t>(j);
            uint64_t state = pairKey * 0x9e3779b97f4a7c15ULL
                           ^ (static_cast<uint64_t>(r) * 0xbf58476d1ce4e5b9ULL)
                           ^ 0x94d049bb133111ebULL;

            float u = dUniform01(state);
            float v = dUniform01(state);
            DVec3 pI = dRandomPointInTriangle(triI, u, v);
            float u2 = dUniform01(state);
            float v2 = dUniform01(state);
            DVec3 pJ = dRandomPointInTriangle(triJ, u2, v2);

            if (!dIsRayBlocked(pI, pJ, nodes, leafTris, tris, i, j)) {
                DVec3 vv = dSub(pJ, pI);
                float distSqr = dSqNorm(vv);
                if (distSqr >= EPSILON) {
                    float cosPhiI = dCosPhi(vv, triI.n);
                    float cosPhiJ = dCosPhi(dSub({0.0f, 0.0f, 0.0f}, vv), triJ.n);
                    if (cosPhiI > 0.0f && cosPhiJ > 0.0f) {
                        contribution = (cosPhiI * cosPhiJ) / (PI * distSqr);
                    }
                }
            }
        }
    }

    unsigned mask = __activemask();
    for (int offset = 8; offset > 0; offset >>= 1) {
        contribution += __shfl_down_sync(mask, contribution, offset, 16);
    }
    if ((gtid % NUM_RAYS) == 0) {
        outKij[pairIdx] = contribution * INV_NUM_RAYS;
    }
}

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

// Flatten the host octree into device-friendly arrays for CUDA traversal.
static int flattenOctreeNode(const Octree& oct, std::vector<DNode>& nodes,
                             std::vector<uint32_t>& leafTris) {
    int myIndex = static_cast<int>(nodes.size());
    nodes.emplace_back();
    DNode& node = nodes.back();
    for (int i = 0; i < 8; ++i) node.child[i] = -1;
    node.center = {oct.center.x, oct.center.y, oct.center.z};
    node.half = {oct.halfExtent.x, oct.halfExtent.y, oct.halfExtent.z};
    node.triOffset = 0;
    node.triCount = 0;

    if (!oct.triangleIndices.empty()) {
        node.triOffset = static_cast<int>(leafTris.size());
        node.triCount = static_cast<int>(oct.triangleIndices.size());
        for (size_t idx : oct.triangleIndices) {
            leafTris.push_back(static_cast<uint32_t>(idx));
        }
        return myIndex;
    }

    for (int i = 0; i < 8; ++i) {
        if (oct.children[i]) {
            int childIndex = flattenOctreeNode(*oct.children[i], nodes, leafTris);
            nodes[myIndex].child[i] = childIndex;
        }
    }
    return myIndex;
}

static void flattenOctree(const Octree& oct, std::vector<DNode>& nodes,
                          std::vector<uint32_t>& leafTris) {
    nodes.clear();
    leafTris.clear();
    if (oct.allTriangles == nullptr || oct.allTriangles->empty()) return;
    flattenOctreeNode(oct, nodes, leafTris);
}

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

    // Initialize areas
    state.areas.resize(state.numTriangles);
#pragma omp parallel for schedule(static)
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
}

// ============================================================================
// Precomputation Phase
// ============================================================================

void computeFormFactors(SimulationState& state) {
    if (g_rank == 0) printf("Computing form factors (Kij)...\n");

    size_t rowStart, rowEnd;
    getRowRange(state.numTriangles, g_rank, g_size, rowStart, rowEnd);
    size_t numLocalRows = rowEnd - rowStart;
    size_t N = state.numTriangles;

    if (numLocalRows > 0) {
        std::vector<DNode> hNodes;
        std::vector<uint32_t> hLeafTris;
        flattenOctree(state.octree, hNodes, hLeafTris);

        std::vector<DTri> hTris(N);
#pragma omp parallel for schedule(static)
        for (size_t k = 0; k < N; ++k) {
            const Triangle& t = state.triangles[k];
            hTris[k] = {
                {t.a.x, t.a.y, t.a.z},
                {t.b.x, t.b.y, t.b.z},
                {t.c.x, t.c.y, t.c.z},
                {t._normal.x, t._normal.y, t._normal.z}
            };
        }

        DTri* dTris = nullptr;
        DNode* dNodes = nullptr;
        uint32_t* dLeafTris = nullptr;
        float* dKij = nullptr;

        size_t numPairs = numLocalRows * N;
        cudaMalloc(&dTris, N * sizeof(DTri));
        cudaMalloc(&dNodes, hNodes.size() * sizeof(DNode));
        cudaMalloc(&dLeafTris, hLeafTris.size() * sizeof(uint32_t));
        cudaMalloc(&dKij, numPairs * sizeof(float));

        cudaMemcpy(dTris, hTris.data(), N * sizeof(DTri), cudaMemcpyHostToDevice);
        cudaMemcpy(dNodes, hNodes.data(), hNodes.size() * sizeof(DNode), cudaMemcpyHostToDevice);
        if (!hLeafTris.empty()) {
            cudaMemcpy(dLeafTris, hLeafTris.data(), hLeafTris.size() * sizeof(uint32_t),
                       cudaMemcpyHostToDevice);
        }

        size_t totalThreads = numPairs * static_cast<size_t>(NUM_RAYS);
        size_t numBlocks = (totalThreads + 255) / 256;
        computeKijKernel<<<static_cast<unsigned int>(numBlocks), 256>>>(
            dTris, dNodes, dLeafTris, dKij,
            static_cast<uint32_t>(N), rowStart, numLocalRows);

        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            if (g_rank == 0) {
                fprintf(stderr, "CUDA error in form factor kernel: %s\n",
                        cudaGetErrorString(err));
            }
        }

        cudaMemcpy(state.kij.data() + rowStart * N, dKij,
                   numPairs * sizeof(float), cudaMemcpyDeviceToHost);

        cudaFree(dTris);
        cudaFree(dNodes);
        cudaFree(dLeafTris);
        cudaFree(dKij);
    }

    if (g_rank == 0) {
        printf("  Progress: %zu/%zu triangles\n", state.numTriangles, state.numTriangles);
    }
}

void computeTimeDelays(SimulationState& state) {
    if (g_rank == 0) printf("Computing time delays (Tau)...\n");

    size_t rowStart, rowEnd;
    getRowRange(state.numTriangles, g_rank, g_size, rowStart, rowEnd);
    size_t N = state.numTriangles;

#pragma omp parallel for schedule(static)
    for (size_t i = rowStart; i < rowEnd; ++i) {
        for (size_t j = 0; j < N; ++j) {
            if (i == j) continue;
            state.tau[state.idx2d(i, j)] = computeTau(
                state.triangles[i], state.triangles[j]);
        }
    }
}

// ============================================================================
// Simulation Phase (Wave Propagation)
// ============================================================================

void runSimulation(SimulationState& state) {
    if (g_rank == 0) printf("Running wave propagation simulation...\n");

    size_t rowStart, rowEnd;
    getRowRange(state.numTriangles, g_rank, g_size, rowStart, rowEnd);
    size_t N = state.numTriangles;

    std::vector<int> counts, displs;
    makeGatherParams(N, g_size, counts, displs);

    for (size_t t = 0; t < state.numTimesteps; ++t) {
#pragma omp parallel for schedule(static)
        for (size_t i = rowStart; i < rowEnd; ++i) {
            val_t sumB = ZERO;

            for (size_t j = 0; j < N; ++j) {
                if (i == j) continue;

                int tauij = state.tau[state.idx2d(i, j)];

                // Skip if wave hasn't yet propagated from j to i
                if (static_cast<int>(t) < tauij) continue;

                val_t kij = state.kij[state.idx2d(i, j)];
                if (kij <= ZERO) continue;

                // Get radiosity from source triangle at time when emission occurred
                size_t srcTime = t - static_cast<size_t>(tauij);
                val_t radJ = state.radB[state.idxTN(srcTime, j)];
                if (radJ <= ZERO) continue;

                // Accumulate contribution: form factor * area * source radiosity
                sumB += std::min(kij * state.areas[j], ONE) * radJ;
            }

            // Update radiosity: reflection + emission
            state.radB[state.idxTN(t, i)] = state.rho[i] * sumB + state.radE[state.idxTN(t, i)];
        }

        if (g_size > 1) {
            val_t* rowBase = state.radB.data() + t * N;
            MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_FLOAT, rowBase,
                           counts.data(), displs.data(), MPI_FLOAT, MPI_COMM_WORLD);
        }

        if (g_rank == 0 && ((t + 1) % 10 == 0 || t + 1 == state.numTimesteps)) {
            printf("  Timestep %zu/%zu\n", t + 1, state.numTimesteps);
        }
    }
}

// ============================================================================
// Distance Computation (Cross-Correlation)
// ============================================================================

void computeDistances(SimulationState& state) {
    if (g_rank == 0) printf("Computing distances via cross-correlation...\n");

    size_t rowStart, rowEnd;
    getRowRange(state.numTriangles, g_rank, g_size, rowStart, rowEnd);
    size_t N = state.numTriangles;

#pragma omp parallel for schedule(static)
    for (size_t i = rowStart; i < rowEnd; ++i) {
        val_t maxCorr = ZERO;
        int bestT = 0;

        // Discrete cross-correlation to find time delay
        for (size_t t = 0; t < state.numTimesteps; ++t) {
            val_t sum = ZERO;

            for (size_t tt = t; tt < state.numTimesteps; ++tt) {
                val_t pB = state.radB[state.idxTN(tt, i)];
                val_t pS = state.radB[state.idxTN(tt - t, state.sourceIndex)];
                sum += pS * pB;
            }

            if (sum > maxCorr) {
                maxCorr = sum;
                bestT = static_cast<int>(t);
            }
        }

        state.distances[i] = WAVE_SPEED * static_cast<val_t>(bestT);
    }

    if (g_size > 1) {
        std::vector<int> counts, displs;
        makeGatherParams(N, g_size, counts, displs);
        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_FLOAT, state.distances.data(),
                       counts.data(), displs.data(), MPI_FLOAT, MPI_COMM_WORLD);
    }
}

// ============================================================================
// Validation
// ============================================================================

bool validateResults(const SimulationState& state) {
    if (g_rank == 0) printf("\nValidation:\n");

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
            if (g_rank == 0)
                printf("  ERROR: Negative distance at triangle %zu: %f\n", i, d);
        }
        if (!std::isfinite(d)) {
            if (g_rank == 0)
                printf("  ERROR: Non-finite distance at triangle %zu: %f\n", i, d);
            return false;
        }
        minDist = std::min(minDist, d);
        maxDist = std::max(maxDist, d);
        sumDist += d;
        if (d > EPSILON) nonZeroCount++;
    }

    if (g_rank == 0) {
        printf("  Distance range: [%.4f, %.4f]\n", minDist, maxDist);
        printf("  Average distance: %.4f\n", sumDist / static_cast<val_t>(state.numTriangles));
        printf("  Non-zero distances: %d/%zu\n", nonZeroCount, state.numTriangles);
    }

    // Check source distance is zero or very small
    val_t srcDist = state.distances[state.sourceIndex];
    if (g_rank == 0 && srcDist > WAVE_SPEED * 2) {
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

    if (g_rank == 0)
        printf("  Triangles receiving energy: %d/%zu\n", receivedEnergy, state.numTriangles);

    if (receivedEnergy == 0) {
        if (g_rank == 0)
            printf("  ERROR: No triangles received energy - simulation failed\n");
        return false;
    }

    // Check Kij matrix (should have some non-zero entries)
    size_t rowStart, rowEnd;
    getRowRange(state.numTriangles, g_rank, g_size, rowStart, rowEnd);
    long long localNonZeroKij = 0;
    for (size_t i = rowStart; i < rowEnd; ++i) {
        for (size_t j = 0; j < state.numTriangles; ++j) {
            if (state.kij[state.idx2d(i, j)] > EPSILON) localNonZeroKij++;
        }
    }
    long long nonZeroKij = localNonZeroKij;
    if (g_size > 1) {
        MPI_Allreduce(&localNonZeroKij, &nonZeroKij, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    }
    if (g_rank == 0) {
        size_t totalPairs = state.numTriangles * state.numTriangles;
        printf("  Non-zero form factors: %lld/%zu (%.2f%%)\n",
               nonZeroKij, totalPairs,
               100.0f * static_cast<float>(nonZeroKij) / static_cast<float>(totalPairs));
    }

    if (nonZeroKij == 0) {
        if (g_rank == 0)
            printf("  ERROR: All form factors are zero - visibility computation failed\n");
        return false;
    }

    if (!allNonNegative) {
        return false;
    }

    if (g_rank == 0) printf("  Validation: PASSED\n");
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

    // Map each MPI rank to a GPU (one rank per local GPU, wrapping if needed)
    int localRank = 0;
    {
        MPI_Comm sharedComm;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &sharedComm);
        MPI_Comm_rank(sharedComm, &localRank);
        MPI_Comm_free(&sharedComm);
    }
    int deviceCount = 0;
    cudaGetDeviceCount(&deviceCount);
    if (deviceCount > 0) {
        cudaSetDevice(localRank % deviceCount);
    }

    int targetTriangles = 320;
    int timesteps = 50;
    int sourceIdx = 0;
    val_t reflectivity = 0.8f;
    bool validate = false;
    bool printResults = false;
    bool exitEarly = false;
    int exitCode = 0;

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
            exitEarly = true;
        } else {
            if (g_rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            exitEarly = true;
            exitCode = 1;
        }
    }

    if (exitEarly) {
        MPI_Finalize();
        return exitCode;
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

    if (g_rank == 0) printf("\n");

    // Precomputation
    MPI_Barrier(MPI_COMM_WORLD);
    auto startPre = std::chrono::high_resolution_clock::now();

    computeTimeDelays(state);
    computeFormFactors(state);

    MPI_Barrier(MPI_COMM_WORLD);
    auto endPre = std::chrono::high_resolution_clock::now();
    auto preDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endPre - startPre).count();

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

    if (g_rank == 0) {
        printf("Distance computation time: %ld ms\n", distDuration);
        printf("\n");
    }

    // Total time
    long localDurations[3] = {preDuration, simDuration, distDuration};
    long maxDurations[3] = {};
    MPI_Reduce(localDurations, maxDurations, 3, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    long totalTime = maxDurations[0] + maxDurations[1] + maxDurations[2];
    if (g_rank == 0) printf("Total computation time: %ld ms\n", totalTime);

    // Performance metrics
    size_t n = state.numTriangles;
    size_t t = state.numTimesteps;
    double kijOps = static_cast<double>(n * n);
    double simOps = static_cast<double>(n * n * t);
    double distOps = static_cast<double>(n * t * t);

    if (g_rank == 0) {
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
    }

    // Print results for external validation
    if (printResults && g_rank == 0) {
        // Convert distances to double for output
        std::vector<double> distData(state.distances.begin(), state.distances.end());
        print_results(distData, "Distances");
    }

    // Validation
    if (validate) {
        if (!validateResults(state)) {
            exitCode = 1;
        }
    }

    MPI_Finalize();
    return exitCode;
}
