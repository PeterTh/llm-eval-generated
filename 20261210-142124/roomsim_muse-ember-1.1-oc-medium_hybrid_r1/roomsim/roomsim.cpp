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

#include <omp.h>
#include <mpi.h>
#include <cuda_runtime.h>

#include "../common/results_output.hpp"

// Hybrid execution context: MPI partition + per-rank CUDA device.
static int g_rank = 0;
static int g_size = 1;
static size_t g_rowBegin = 0;   // first receiver row owned by this rank
static size_t g_rowEnd = 0;     // one past last owned row
static bool g_gpuReady = false;

static inline size_t rowsOwnedFor(int r, size_t n, int sz) {
    size_t base = n / static_cast<size_t>(sz);
    size_t rem = n % static_cast<size_t>(sz);
    return base + (static_cast<size_t>(r) < rem ? 1 : 0);
}
static inline size_t rowBeginFor(int r, size_t n, int sz) {
    size_t base = n / static_cast<size_t>(sz);
    size_t rem = n % static_cast<size_t>(sz);
    size_t rr = static_cast<size_t>(r);
    return rr * base + std::min(rr, rem);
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
// Flattened octree + CUDA kernels
// ============================================================================

struct DVec3 { float x, y, z; };
struct DTri { DVec3 a, b, c, n; };
struct DNode {
    float cx, cy, cz;       // center
    float hx, hy, hz;       // half extent
    int child[8];           // -1 if none
    int triStart;           // into nodeTris (leaf only)
    int triCount;           // >0 => leaf
};

static std::vector<DTri> g_dtrisHost;
static std::vector<DNode> g_dnodesHost;
static std::vector<int> g_dnodeTrisHost;
static DTri* g_dTris = nullptr;
static DNode* g_dNodes = nullptr;
static int* g_dNodeTris = nullptr;
static float* g_dKij = nullptr;    // owned rows x N
static int* g_dTau = nullptr;      // owned rows x N
static float* g_dAreas = nullptr;
static float* g_dRho = nullptr;
static float* g_dRadB = nullptr;   // full T x N replica on device
static float* g_dRands = nullptr;
static int* g_dOffsets = nullptr;
static std::vector<float> g_hostRadB;  // full T x N replica on host

static int flattenNode(const Octree& node) {
    DNode dn{};
    for (int i = 0; i < 8; ++i) dn.child[i] = -1;
    dn.cx = node.center.x; dn.cy = node.center.y; dn.cz = node.center.z;
    dn.hx = node.halfExtent.x; dn.hy = node.halfExtent.y; dn.hz = node.halfExtent.z;
    dn.triStart = -1; dn.triCount = 0;
    int id = static_cast<int>(g_dnodesHost.size());
    g_dnodesHost.push_back(dn);
    if (!node.triangleIndices.empty()) {
        g_dnodesHost[id].triStart = static_cast<int>(g_dnodeTrisHost.size());
        g_dnodesHost[id].triCount = static_cast<int>(node.triangleIndices.size());
        for (size_t t : node.triangleIndices) g_dnodeTrisHost.push_back(static_cast<int>(t));
        return id;
    }
    for (int i = 0; i < 8; ++i) {
        if (node.children[i]) {
            int cid = flattenNode(*node.children[i]);
            g_dnodesHost[id].child[i] = cid;
        }
    }
    return id;
}

__device__ __forceinline__ float ddot(DVec3 a, DVec3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
__device__ __forceinline__ DVec3 dsub(DVec3 a, DVec3 b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
__device__ __forceinline__ DVec3 dadd(DVec3 a, DVec3 b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
__device__ __forceinline__ DVec3 dcross(DVec3 a, DVec3 b) {
    return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}
__device__ __forceinline__ float dsqrt(float v) { return sqrtf(v); }

__device__ __forceinline__ float dRayTri(DVec3 orig, DVec3 dir, DVec3 v0, DVec3 v1, DVec3 v2) {
    DVec3 e1 = dsub(v1, v0);
    DVec3 e2 = dsub(v2, v0);
    DVec3 pvec = dcross(dir, e2);
    float det = ddot(e1, pvec);
    if (fabsf(det) < 1e-6f) return 3.402823466e38f;
    float invDet = 1.0f / det;
    DVec3 tvec = dsub(orig, v0);
    float u = ddot(tvec, pvec) * invDet;
    if (u < 0.0f || u > 1.0f) return 3.402823466e38f;
    DVec3 qvec = dcross(tvec, e1);
    float v = ddot(dir, qvec) * invDet;
    if (v < 0.0f || u + v > 1.0f) return 3.402823466e38f;
    return ddot(e2, qvec) * invDet;
}

// Identical segment-vs-box test to Octree::rayIntersectsBox.
__device__ __forceinline__ bool dRayBox(DVec3 p1, DVec3 p2, const DNode& nd) {
    DVec3 d = {(p2.x-p1.x)*0.5f, (p2.y-p1.y)*0.5f, (p2.z-p1.z)*0.5f};
    DVec3 c = {p1.x+d.x-nd.cx, p1.y+d.y-nd.cy, p1.z+d.z-nd.cz};
    DVec3 ad = {fabsf(d.x), fabsf(d.y), fabsf(d.z)};
    if (fabsf(c.x) > nd.hx + ad.x) return false;
    if (fabsf(c.y) > nd.hy + ad.y) return false;
    if (fabsf(c.z) > nd.hz + ad.z) return false;
    if (fabsf(d.y*c.z - d.z*c.y) > nd.hy*ad.z + nd.hz*ad.y + 1e-6f) return false;
    if (fabsf(d.z*c.x - d.x*c.z) > nd.hz*ad.x + nd.hx*ad.z + 1e-6f) return false;
    if (fabsf(d.x*c.y - d.y*c.x) > nd.hx*ad.y + nd.hy*ad.x + 1e-6f) return false;
    return true;
}

__device__ __forceinline__ bool dRayBlocked(DVec3 from, DVec3 to,
                                             const DNode* __restrict__ nodes,
                                             const DTri* __restrict__ tris,
                                             const int* __restrict__ nodeTris,
                                             int srcIdx, int dstIdx) {
    DVec3 dir = dsub(to, from);
    float len2 = ddot(dir, dir);
    float rayLen = dsqrt(len2);
    if (rayLen < 1e-6f) return true;
    DVec3 dirN = {dir.x/rayLen, dir.y/rayLen, dir.z/rayLen};
    int stack[256];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        const DNode& nd = nodes[stack[--sp]];
        if (nd.triCount > 0) {
            for (int k = 0; k < nd.triCount; ++k) {
                int idx = nodeTris[nd.triStart + k];
                if (idx == srcIdx || idx == dstIdx) continue;
                const DTri& t = tris[idx];
                float dist = dRayTri(from, dirN, t.a, t.b, t.c);
                if (dist > 1e-6f && dist < rayLen - 1e-6f) return true;
            }
        } else {
            for (int i = 7; i >= 0; --i) {
                int cid = nd.child[i];
                if (cid >= 0 && sp < 256 && dRayBox(from, to, nodes[cid])) stack[sp++] = cid;
            }
        }
    }
    return false;
}

__device__ __forceinline__ float dCosPhi(DVec3 v, DVec3 normal) {
    float n = dsqrt(ddot(v, v));
    if (n <= 1e-6f) return 0.0f;
    float c = ddot(v, normal) / n;
    return c > 0.0f ? c : 0.0f;
}

// One thread per (i,j) pair in [kernRowBegin, kernRowBegin+kernRows).
// offsets are per chunk-row: index (i-chunkBegin)*N+j, -1 => culled/diagonal.
__global__ void kijKernel(const DTri* __restrict__ tris,
                          const DNode* __restrict__ nodes,
                          const int* __restrict__ nodeTris,
                          const float* __restrict__ rands,
                          const int* __restrict__ offsets,
                          int chunkBegin, int N,
                          int kernRowBegin, int kernRows,
                          float* __restrict__ kijOut /* owned-rows base */) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = kernRows * N;
    if (idx >= total) return;
    int localRow = idx / N;
    int i = kernRowBegin + localRow;
    int j = idx - localRow * N;
    float* out = &kijOut[(i - kernRowBegin) * N + j]; // kijOut points at kern first owned row storage offset by caller via pointer arithmetic wrapper below
    // NOTE: caller passes kijOut already offset to kernRowBegin's storage row.
    if (i == j) { *out = 0.0f; return; }
    int off = offsets[(i - chunkBegin) * N + j];
    if (off < 0) { *out = 0.0f; return; }
    const DTri& ti = tris[i];
    const DTri& tj = tris[j];
    DVec3 abI = dsub(ti.b, ti.a), acI = dsub(ti.c, ti.a);
    DVec3 abJ = dsub(tj.b, tj.a), acJ = dsub(tj.c, tj.a);
    float kij = 0.0f;
    for (int r = 0; r < 16; ++r) {
        const float* rp = rands + off + r * 4;
        float uI = rp[0], vI = rp[1];
        if (uI + vI > 1.0f) { uI = 1.0f - uI; vI = 1.0f - vI; }
        float uJ = rp[2], vJ = rp[3];
        if (uJ + vJ > 1.0f) { uJ = 1.0f - uJ; vJ = 1.0f - vJ; }
        DVec3 pI = {ti.a.x + abI.x*uI + acI.x*vI, ti.a.y + abI.y*uI + acI.y*vI, ti.a.z + abI.z*uI + acI.z*vI};
        DVec3 pJ = {tj.a.x + abJ.x*uJ + acJ.x*vJ, tj.a.y + abJ.y*uJ + acJ.y*vJ, tj.a.z + abJ.z*uJ + acJ.z*vJ};
        if (dRayBlocked(pI, pJ, nodes, tris, nodeTris, i, j)) continue;
        DVec3 v = dsub(pJ, pI);
        float distSqr = ddot(v, v);
        if (distSqr < 1e-6f) continue;
        float cin = dCosPhi(v, ti.n);
        DVec3 nv = {-v.x, -v.y, -v.z};
        float cjn = dCosPhi(nv, tj.n);
        if (cin <= 0.0f || cjn <= 0.0f) continue;
        kij += (cin * cjn) / (3.14159265358979323846f * distSqr);
    }
    *out = kij * (1.0f / 16.0f);
}

__global__ void tauKernel(const DTri* __restrict__ tris, int N,
                          int rowBegin, int rows, int* __restrict__ tauOut) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * N) return;
    int lr = idx / N; int i = rowBegin + lr; int j = idx - lr * N;
    if (i == j) { tauOut[idx] = 0; return; }
    const DTri& a = tris[i]; const DTri& b = tris[j];
    float dx = (a.a.x+a.b.x+a.c.x)/3.0f - (b.a.x+b.b.x+b.c.x)/3.0f;
    float dy = (a.a.y+a.b.y+a.c.y)/3.0f - (b.a.y+b.b.y+b.c.y)/3.0f;
    float dz = (a.a.z+a.b.z+a.c.z)/3.0f - (b.a.z+b.b.z+b.c.z)/3.0f;
    float dist = dsqrt(dx*dx + dy*dy + dz*dz);
    tauOut[idx] = (int)ceilf(dist * 2.0f);
}

__global__ void simKernel(const float* __restrict__ kij,
                          const int* __restrict__ tau,
                          const float* __restrict__ areas,
                          const float* __restrict__ rho,
                          float* __restrict__ radB,
                          int N, int rowBegin, int rows, int t, int T, int source) {
    int lr = blockIdx.x * blockDim.x + threadIdx.x;
    if (lr >= rows) return;
    int i = rowBegin + lr;
    float sumB = 0.0f;
    const float* krow = kij + lr * N;
    const int* trow = tau + lr * N;
    for (int j = 0; j < N; ++j) {
        if (j == i) continue;
        int tauij = trow[j];
        if (t < tauij) continue;
        float kv = krow[j];
        if (kv <= 0.0f) continue;
        float radJ = radB[(size_t)(t - tauij) * N + j];
        if (radJ <= 0.0f) continue;
        float w = kv * areas[j];
        if (w > 1.0f) w = 1.0f;
        sumB += w * radJ;
    }
    float emit = (t < T / 2 && i == source) ? 1.0f : 0.0f;
    radB[(size_t)t * N + i] = rho[i] * sumB + emit;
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
    // Advance the raw stream by n outputs (each uniform_real float draw
    // consumes exactly one raw mt19937 output) without materializing them.
    void discardWords(uint64_t n) { rng.discard(static_cast<unsigned long long>(n)); }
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
// Hybrid setup: MPI partition + CUDA device buffers (flattened octree)
// ============================================================================

static void gpuCheck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        fprintf(stderr, "rank %d CUDA error at %s: %s\n", g_rank, what, cudaGetErrorString(e));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

static void setupHybrid(SimulationState& state) {
    if (g_gpuReady) return;
    size_t N = state.numTriangles;
    g_rowBegin = rowBeginFor(g_rank, N, g_size);
    g_rowEnd = g_rowBegin + rowsOwnedFor(g_rank, N, g_size);
    size_t rowsOwned = g_rowEnd - g_rowBegin;

    int ngpu = 0;
    gpuCheck(cudaGetDeviceCount(&ngpu), "cudaGetDeviceCount");
    if (ngpu <= 0) { fprintf(stderr, "rank %d: no CUDA device available\n", g_rank); MPI_Abort(MPI_COMM_WORLD, 1); }
    gpuCheck(cudaSetDevice(g_rank % ngpu), "cudaSetDevice");

    // Flatten triangles and octree.
    g_dtrisHost.clear(); g_dtrisHost.reserve(N);
    for (const auto& t : state.triangles) {
        DTri d;
        d.a = {t.a.x, t.a.y, t.a.z}; d.b = {t.b.x, t.b.y, t.b.z};
        d.c = {t.c.x, t.c.y, t.c.z};
        Vec3 n = t.normal();
        d.n = {n.x, n.y, n.z};
        g_dtrisHost.push_back(d);
    }
    g_dnodesHost.clear(); g_dnodeTrisHost.clear();
    if (N > 0) flattenNode(state.octree);

    size_t m1 = std::max<size_t>(rowsOwned * N, 1);
    gpuCheck(cudaMalloc(&g_dTris, N * sizeof(DTri)), "malloc tris");
    gpuCheck(cudaMalloc(&g_dNodes, g_dnodesHost.size() * sizeof(DNode)), "malloc nodes");
    gpuCheck(cudaMalloc(&g_dNodeTris, std::max<size_t>(g_dnodeTrisHost.size(), 1) * sizeof(int)), "malloc nodeTris");
    gpuCheck(cudaMalloc(&g_dKij, m1 * sizeof(float)), "malloc kij");
    gpuCheck(cudaMalloc(&g_dTau, m1 * sizeof(int)), "malloc tau");
    gpuCheck(cudaMalloc(&g_dAreas, N * sizeof(float)), "malloc areas");
    gpuCheck(cudaMalloc(&g_dRho, N * sizeof(float)), "malloc rho");
    gpuCheck(cudaMalloc(&g_dRadB, std::max<size_t>(state.numTimesteps * N, 1) * sizeof(float)), "malloc radB");
    gpuCheck(cudaMemset(g_dRadB, 0, std::max<size_t>(state.numTimesteps * N, 1) * sizeof(float)), "memset radB");
    gpuCheck(cudaMemset(g_dKij, 0, m1 * sizeof(float)), "memset kij");
    gpuCheck(cudaMemcpy(g_dTris, g_dtrisHost.data(), N * sizeof(DTri), cudaMemcpyHostToDevice), "copy tris");
    gpuCheck(cudaMemcpy(g_dNodes, g_dnodesHost.data(), g_dnodesHost.size() * sizeof(DNode), cudaMemcpyHostToDevice), "copy nodes");
    gpuCheck(cudaMemcpy(g_dNodeTris, g_dnodeTrisHost.data(), g_dnodeTrisHost.size() * sizeof(int), cudaMemcpyHostToDevice), "copy nodeTris");
    gpuCheck(cudaMemcpy(g_dAreas, state.areas.data(), N * sizeof(float), cudaMemcpyHostToDevice), "copy areas");
    gpuCheck(cudaMemcpy(g_dRho, state.rho.data(), N * sizeof(float), cudaMemcpyHostToDevice), "copy rho");
    g_hostRadB.assign(state.numTimesteps * N, 0.0f);
    g_gpuReady = true;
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

    if (g_rank == 0) printf("Generated icosphere mesh with %zu triangles\n", state.numTriangles);

    // Build octree for spatial acceleration
    if (g_rank == 0) printf("Building octree...\n");
    state.octree.build(state.triangles);

    // Initialize areas (OpenMP)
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

void computeTimeDelays(SimulationState& state) {
    setupHybrid(state);
    if (g_rank == 0) printf("Computing time delays (Tau)...\n");
    size_t N = state.numTriangles;
    size_t rowsOwned = g_rowEnd - g_rowBegin;
    if (rowsOwned > 0) {
        int blocks = static_cast<int>((rowsOwned * N + 255) / 256);
        tauKernel<<<blocks, 256>>>(g_dTris, static_cast<int>(N),
                                   static_cast<int>(g_rowBegin),
                                   static_cast<int>(rowsOwned), g_dTau);
        gpuCheck(cudaDeviceSynchronize(), "tauKernel");
        // Mirror owned tau rows on host (rank 0 gathers for completeness).
        gpuCheck(cudaMemcpy(&state.tau[g_rowBegin * N], g_dTau,
                            rowsOwned * N * sizeof(int), cudaMemcpyDeviceToHost), "copy tau");
    }
    // Gather full tau matrix to rank 0.
    std::vector<int> recvCounts(g_size), displs(g_size);
    for (int r = 0; r < g_size; ++r) {
        recvCounts[r] = static_cast<int>(rowsOwnedFor(r, N, g_size) * N);
        displs[r] = static_cast<int>(rowBeginFor(r, N, g_size) * N);
    }
    int* recvBuf = (g_rank == 0) ? state.tau.data() : nullptr;
    MPI_Gatherv(rowsOwned > 0 ? &state.tau[g_rowBegin * N] : nullptr,
                static_cast<int>(rowsOwned * N), MPI_INT,
                recvBuf, recvCounts.data(), displs.data(), MPI_INT, 0, MPI_COMM_WORLD);
}

void computeFormFactors(SimulationState& state) {
    setupHybrid(state);
    if (g_rank == 0) printf("Computing form factors (Kij)...\n");
    const size_t N = state.numTriangles;

    // Chunk rows so the exact sequential RNG stream fits in memory.
    // Every rank scans the chunk's culling pattern (deterministic,
    // identical on all ranks), fast-forwards its own mt19937 by raw
    // discard() to its owned segment, materializes only that segment
    // in the original draw order, then discards the chunk tail to
    // restore the invariant for the next chunk. No per-chunk MPI
    // synchronization is needed; ranks drift freely between gathers.
    const size_t targetWords = size_t(1) << 23;  // 8M words (~32 MB) per chunk
    size_t chunkRows = targetWords / std::max<size_t>(size_t(1), N * NUM_RAYS * 4);
    if (chunkRows == 0) chunkRows = 1;
    if (chunkRows > 256) chunkRows = 256;
    size_t capWords = chunkRows * N * NUM_RAYS * 4;
    gpuCheck(cudaMalloc(&g_dRands, std::max<size_t>(capWords, 1) * sizeof(float)), "malloc rands");
    gpuCheck(cudaMalloc(&g_dOffsets, std::max<size_t>(chunkRows * N, 1) * sizeof(int)), "malloc offsets");

    RandomGenerator rng(42);
    std::vector<float> recvRands;
    std::vector<int> recvOffsets;
    size_t lastPrint = 0;

    for (size_t chunkBegin = 0; chunkBegin < N; chunkBegin += chunkRows) {
        size_t chunkEnd = std::min(chunkBegin + chunkRows, N);
        size_t kernBegin = std::max(chunkBegin, g_rowBegin);
        size_t kernEnd = std::min(chunkEnd, g_rowEnd);
        size_t kernRows = (kernEnd > kernBegin) ? (kernEnd - kernBegin) : 0;

        recvOffsets.assign(kernRows * N, -1);
        // Scan chunk culling pattern in original order; record owned
        // pairs' word offsets relative to this rank's segment start.
        int64_t segB = -1, segE = 0;
        uint64_t wordCtr = 0;
        for (size_t i = chunkBegin; i < chunkEnd; ++i) {
            const Triangle& triI = state.triangles[i];
            bool owned = (i >= kernBegin && i < kernEnd);
            for (size_t j = 0; j < N; ++j) {
                if (i == j) continue;
                const Triangle& triJ = state.triangles[j];
                if (triI.normal().dot(triJ.normal()) > 0.99f) continue;  // culled: no draws
                if (owned) {
                    if (segB < 0) segB = static_cast<int64_t>(wordCtr);
                    recvOffsets[(i - kernBegin) * N + j] = static_cast<int>(wordCtr - segB);
                    segE = static_cast<int64_t>(wordCtr) + NUM_RAYS * 4;
                }
                wordCtr += NUM_RAYS * 4;
            }
        }
        uint64_t chunkWords = wordCtr;
        uint64_t segWords = (segB >= 0) ? static_cast<uint64_t>(segE - segB) : 0;
        uint64_t skipBefore = (segB >= 0) ? static_cast<uint64_t>(segB) : chunkWords;

        // Position stream at segment start, materialize segment in
        // original order, then discard tail to chunk end.
        rng.discardWords(skipBefore);
        if (segWords > 0) {
            recvRands.assign(static_cast<size_t>(segWords), 0.0f);
            float* rp = recvRands.data();
            size_t cur = 0;
            for (size_t i = kernBegin; i < kernEnd; ++i) {
                const Triangle& triI = state.triangles[i];
                for (size_t j = 0; j < N; ++j) {
                    if (i == j) continue;
                    const Triangle& triJ = state.triangles[j];
                    if (triI.normal().dot(triJ.normal()) > 0.99f) continue;
                    for (int r = 0; r < NUM_RAYS * 4; ++r) rp[cur++] = rng.rand();
                }
            }
        }
        rng.discardWords(chunkWords - skipBefore - segWords);

        if (kernRows > 0) {
            gpuCheck(cudaMemcpy(g_dRands, recvRands.data(),
                                std::max<size_t>(static_cast<size_t>(segWords), 1) * sizeof(float),
                                cudaMemcpyHostToDevice), "copy rands");
            gpuCheck(cudaMemcpy(g_dOffsets, recvOffsets.data(),
                                kernRows * N * sizeof(int), cudaMemcpyHostToDevice), "copy offsets");
            int blocks = static_cast<int>((kernRows * N + 255) / 256);
            float* kijPtr = g_dKij + (kernBegin - g_rowBegin) * N;
            kijKernel<<<blocks, 256>>>(g_dTris, g_dNodes, g_dNodeTris, g_dRands, g_dOffsets,
                                       static_cast<int>(kernBegin), static_cast<int>(N),
                                       static_cast<int>(kernBegin), static_cast<int>(kernRows),
                                       kijPtr);
            gpuCheck(cudaDeviceSynchronize(), "kijKernel");
        }
        if (g_rank == 0 && (chunkEnd == N || chunkEnd - lastPrint >= 100)) {
            printf("  Progress: %zu/%zu triangles\n", chunkEnd, N);
            lastPrint = chunkEnd;
        }
    }

    cudaFree(g_dRands); g_dRands = nullptr;
    cudaFree(g_dOffsets); g_dOffsets = nullptr;

    // Gather owned Kij rows to host; rank 0 assembles the full matrix.
    size_t rowsOwned = g_rowEnd - g_rowBegin;
    if (rowsOwned > 0) {
        gpuCheck(cudaMemcpy(&state.kij[g_rowBegin * N], g_dKij,
                            rowsOwned * N * sizeof(float), cudaMemcpyDeviceToHost), "copy kij");
    }
    std::vector<int> recvCounts(g_size), displs(g_size);
    for (int r = 0; r < g_size; ++r) {
        recvCounts[r] = static_cast<int>(rowsOwnedFor(r, N, g_size) * N);
        displs[r] = static_cast<int>(rowBeginFor(r, N, g_size) * N);
    }
    MPI_Gatherv(rowsOwned > 0 ? &state.kij[g_rowBegin * N] : nullptr,
                static_cast<int>(rowsOwned * N), MPI_FLOAT,
                (g_rank == 0) ? state.kij.data() : nullptr,
                recvCounts.data(), displs.data(), MPI_FLOAT, 0, MPI_COMM_WORLD);
}


// ============================================================================
// Simulation Phase (Wave Propagation)
// ============================================================================

void runSimulation(SimulationState& state) {
    setupHybrid(state);
    if (g_rank == 0) printf("Running wave propagation simulation...\n");
    const size_t N = state.numTriangles;
    const size_t T = state.numTimesteps;
    size_t rowsOwned = g_rowEnd - g_rowBegin;

    // Per-rank send/recv counts for all-gathering each radB row.
    std::vector<int> counts(g_size), displs(g_size);
    for (int r = 0; r < g_size; ++r) {
        counts[r] = static_cast<int>(rowsOwnedFor(r, N, g_size));
        displs[r] = static_cast<int>(rowBeginFor(r, N, g_size));
    }
    std::vector<float> ownedRow(std::max<size_t>(rowsOwned, 1));
    std::vector<float> fullRow(N);

    for (size_t t = 0; t < T; ++t) {
        if (rowsOwned > 0) {
            int blocks = static_cast<int>((rowsOwned + 255) / 256);
            simKernel<<<blocks, 256>>>(g_dKij, g_dTau, g_dAreas, g_dRho, g_dRadB,
                                       static_cast<int>(N), static_cast<int>(g_rowBegin),
                                       static_cast<int>(rowsOwned), static_cast<int>(t),
                                       static_cast<int>(T), static_cast<int>(state.sourceIndex));
            gpuCheck(cudaDeviceSynchronize(), "simKernel");
            gpuCheck(cudaMemcpy(ownedRow.data(), g_dRadB + t * N + g_rowBegin,
                                rowsOwned * sizeof(float), cudaMemcpyDeviceToHost), "copy radB row");
        }
        MPI_Allgatherv(rowsOwned > 0 ? ownedRow.data() : nullptr,
                       static_cast<int>(rowsOwned), MPI_FLOAT,
                       fullRow.data(), counts.data(), displs.data(), MPI_FLOAT, MPI_COMM_WORLD);
        // Publish full row to host replica and back to this rank's GPU.
        std::memcpy(&g_hostRadB[t * N], fullRow.data(), N * sizeof(float));
        gpuCheck(cudaMemcpy(g_dRadB + t * N, fullRow.data(), N * sizeof(float), cudaMemcpyHostToDevice), "publish radB row");

        if (g_rank == 0 && ((t + 1) % 10 == 0 || t + 1 == T)) {
            printf("  Timestep %zu/%zu\n", t + 1, T);
        }
    }
    state.radB = g_hostRadB;  // full replica on every rank (rank 0 validates)
}

// ============================================================================
// Distance Computation (Cross-Correlation)
// ============================================================================

void computeDistances(SimulationState& state) {
    setupHybrid(state);
    if (g_rank == 0) printf("Computing distances via cross-correlation...\n");
    const size_t N = state.numTriangles;
    const size_t T = state.numTimesteps;

    // OpenMP over this rank's owned receiver rows; identical summation
    // order to the sequential code within each row's correlation.
#pragma omp parallel for schedule(static)
    for (size_t ii = g_rowBegin; ii < g_rowEnd; ++ii) {
        val_t maxCorr = ZERO;
        int bestT = 0;
        for (size_t t = 0; t < T; ++t) {
            val_t sum = ZERO;
            for (size_t tt = t; tt < T; ++tt) {
                val_t pB = state.radB[tt * N + ii];
                val_t pS = state.radB[(tt - t) * N + state.sourceIndex];
                sum += pS * pB;
            }
            if (sum > maxCorr) {
                maxCorr = sum;
                bestT = static_cast<int>(t);
            }
        }
        state.distances[ii] = WAVE_SPEED * static_cast<val_t>(bestT);
    }

    // Gather distances to rank 0 for output / validation / hash.
    std::vector<int> recvCounts(g_size), displs(g_size);
    for (int r = 0; r < g_size; ++r) {
        recvCounts[r] = static_cast<int>(rowsOwnedFor(r, N, g_size));
        displs[r] = static_cast<int>(rowBeginFor(r, N, g_size));
    }
    size_t rowsOwned = g_rowEnd - g_rowBegin;
    MPI_Gatherv(rowsOwned > 0 ? &state.distances[g_rowBegin] : nullptr,
                static_cast<int>(rowsOwned), MPI_FLOAT,
                (g_rank == 0) ? state.distances.data() : nullptr,
                recvCounts.data(), displs.data(), MPI_FLOAT, 0, MPI_COMM_WORLD);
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
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &g_size);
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
            if (g_rank == 0) { printf("Unknown option: %s\n", argv[i]); printUsage(argv[0]); }
            MPI_Finalize();
            return 1;
        }
    }

    int subdivisions = getSubdivisionsForTriangleCount(targetTriangles);

    if (g_rank == 0) printf("Room Response Simulation Benchmark\n");
    if (g_rank == 0) printf("===================================\n");
    if (g_rank == 0) printf("Target triangles: %d (using %d subdivisions)\n", targetTriangles, subdivisions);
    if (g_rank == 0) printf("Timesteps: %d\n", timesteps);
    if (g_rank == 0) printf("Source triangle: %d\n", sourceIdx);
    if (g_rank == 0) printf("Reflectivity: %.2f\n", reflectivity);
    if (g_rank == 0) printf("Validation: %s\n", validate ? "enabled" : "disabled");
    if (g_rank == 0) printf("\n");

    // Initialize
    SimulationState state;
    initializeSimulation(state, subdivisions, static_cast<size_t>(timesteps),
                         static_cast<size_t>(sourceIdx), reflectivity);

    if (g_rank == 0) printf("\n");

    MPI_Barrier(MPI_COMM_WORLD);
    // Precomputation
    auto startPre = std::chrono::high_resolution_clock::now();

    computeTimeDelays(state);
    computeFormFactors(state);

    auto endPre = std::chrono::high_resolution_clock::now();
    auto preDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endPre - startPre).count();
    MPI_Allreduce(MPI_IN_PLACE, &preDuration, 1, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);

    if (g_rank == 0) printf("Precomputation time: %ld ms\n", preDuration);
    if (g_rank == 0) printf("\n");

    MPI_Barrier(MPI_COMM_WORLD);
    // Simulation
    auto startSim = std::chrono::high_resolution_clock::now();

    runSimulation(state);

    auto endSim = std::chrono::high_resolution_clock::now();
    auto simDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endSim - startSim).count();
    MPI_Allreduce(MPI_IN_PLACE, &simDuration, 1, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);

    if (g_rank == 0) printf("Simulation time: %ld ms\n", simDuration);
    if (g_rank == 0) printf("\n");

    MPI_Barrier(MPI_COMM_WORLD);
    // Distance computation
    auto startDist = std::chrono::high_resolution_clock::now();

    computeDistances(state);

    auto endDist = std::chrono::high_resolution_clock::now();
    auto distDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endDist - startDist).count();
    MPI_Allreduce(MPI_IN_PLACE, &distDuration, 1, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);

    if (g_rank == 0) printf("Distance computation time: %ld ms\n", distDuration);
    if (g_rank == 0) printf("\n");

    // Total time
    long totalTime = preDuration + simDuration + distDuration;
    if (g_rank == 0) printf("Total computation time: %ld ms\n", totalTime);

    // Performance metrics
    size_t n = state.numTriangles;
    size_t t = state.numTimesteps;
    double kijOps = static_cast<double>(n * n);
    double simOps = static_cast<double>(n * n * t);
    double distOps = static_cast<double>(n * t * t);

    if (g_rank == 0) printf("\nPerformance:\n");
    if (g_rank == 0) printf("  Triangles: %zu\n", n);
    if (g_rank == 0) printf("  Timesteps: %zu\n", t);
    if (g_rank == 0) printf("  Form factor computations: %.2e\n", kijOps);
    if (g_rank == 0) printf("  Simulation operations: %.2e\n", simOps);
    if (g_rank == 0) printf("  Distance computations: %.2e\n", distOps);
    if (g_rank == 0) printf("  Total time per triangle: %.4f ms\n", static_cast<double>(totalTime) / n);

    // Memory usage
    size_t memKij = n * n * sizeof(val_t);
    size_t memTau = n * n * sizeof(int);
    size_t memRad = 2 * t * n * sizeof(val_t);
    size_t totalMem = memKij + memTau + memRad;
    if (g_rank == 0) printf("  Memory usage: %.2f MB\n", totalMem / (1024.0 * 1024.0));

    // Hash
    uint64_t hash = computeHash(state);
    if (g_rank == 0) printf("  Result hash: %016lX\n", hash);
    if (g_rank == 0) printf("\n");
    
    // Print results for external validation (rank 0 holds full distances)
    if (printResults && g_rank == 0) {
        std::vector<double> distData(state.distances.begin(), state.distances.end());
        print_results(distData, "Distances");
    }

    int rc = 0;
    if (validate && g_rank == 0) {
        if (!validateResults(state)) rc = 1;
    }
    MPI_Finalize();
    return rc;
}
