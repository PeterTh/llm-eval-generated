/**
 * Room Response Simulation Benchmark
 *
 * Hybrid parallel implementation using MPI (row domain decomposition across
 * ranks), OpenMP (host-side parallel loops / random sampling preparation) and
 * CUDA (form factors, wave propagation and cross-correlation kernels).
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
constexpr int RANDOMS_PER_PAIR = NUM_RAYS * 4;
constexpr float INV_TWO_POW32 = 2.3283064365386962890625e-10f; // 2^-32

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
// Device-side vector and geometry helpers
// ============================================================================

struct DVec3 {
    float x, y, z;
};

struct DTriangle {
    DVec3 a, b, c, n;
};

struct DOctreeNode {
    float cx, cy, cz;
    float hx, hy, hz;
    int child[8];
    int triOffset;
    int triCount;
};

__device__ __forceinline__ DVec3 dadd(const DVec3& a, const DVec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__device__ __forceinline__ DVec3 dsub(const DVec3& a, const DVec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ __forceinline__ DVec3 dscale(const DVec3& a, float s) { return {a.x * s, a.y * s, a.z * s}; }
__device__ __forceinline__ DVec3 ddiv(const DVec3& a, float s) { return {a.x / s, a.y / s, a.z / s}; }
__device__ __forceinline__ DVec3 dneg(const DVec3& a) { return {-a.x, -a.y, -a.z}; }
__device__ __forceinline__ float ddot(const DVec3& a, const DVec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ DVec3 dcross(const DVec3& a, const DVec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
__device__ __forceinline__ float dsquaredNorm(const DVec3& a) { return a.x * a.x + a.y * a.y + a.z * a.z; }
__device__ __forceinline__ float dnorm(const DVec3& a) { return sqrtf(dsquaredNorm(a)); }

__device__ __forceinline__ float dcosPhi(const DVec3& v, const DVec3& normal) {
    float vNorm = dnorm(v);
    if (vNorm <= EPSILON) return ZERO;
    float val = ddot(v, normal) / vNorm;
    return val > ZERO ? val : ZERO;
}

__device__ __forceinline__ float dRayTriangleIntersect(const DVec3& orig, const DVec3& dir,
                                                       const DVec3& v0, const DVec3& v1, const DVec3& v2) {
    DVec3 e1 = dsub(v1, v0);
    DVec3 e2 = dsub(v2, v0);
    DVec3 pvec = dcross(dir, e2);
    float det = ddot(e1, pvec);

    const float maxVal = 3.4028234663852886e+38f;
    if (fabsf(det) < EPSILON) return maxVal;

    float invDet = 1.0f / det;
    DVec3 tvec = dsub(orig, v0);
    float u = ddot(tvec, pvec) * invDet;
    if (u < 0.0f || u > 1.0f) return maxVal;

    DVec3 qvec = dcross(tvec, e1);
    float v = ddot(dir, qvec) * invDet;
    if (v < 0.0f || u + v > 1.0f) return maxVal;

    return ddot(e2, qvec) * invDet;
}

__device__ __forceinline__ bool dRayIntersectsBox(const DOctreeNode& node,
                                                  const DVec3& p1, const DVec3& p2) {
    DVec3 d = dscale(dsub(p2, p1), 0.5f);
    DVec3 center = {node.cx, node.cy, node.cz};
    DVec3 p1d = dadd(p1, d);
    DVec3 c = dsub(p1d, center);
    DVec3 ad = {fabsf(d.x), fabsf(d.y), fabsf(d.z)};

    if (fabsf(c.x) > node.hx + ad.x) return false;
    if (fabsf(c.y) > node.hy + ad.y) return false;
    if (fabsf(c.z) > node.hz + ad.z) return false;

    if (fabsf(d.y * c.z - d.z * c.y) > node.hy * ad.z + node.hz * ad.y + EPSILON) return false;
    if (fabsf(d.z * c.x - d.x * c.z) > node.hz * ad.x + node.hx * ad.z + EPSILON) return false;
    if (fabsf(d.x * c.y - d.y * c.x) > node.hx * ad.y + node.hy * ad.x + EPSILON) return false;

    return true;
}

__device__ __forceinline__ bool dApplyToTris(const DVec3& from, const DVec3& to,
                                            const DVec3& dirNorm, float rayLen,
                                            int srcTriIdx, int dstTriIdx,
                                            const DOctreeNode* __restrict__ nodes,
                                            const int* __restrict__ flatTris,
                                            const DTriangle* __restrict__ tris) {
    int stack[128];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        int nodeIdx = stack[--sp];
        const DOctreeNode& node = nodes[nodeIdx];
        if (node.triCount > 0) {
            for (int k = 0; k < node.triCount; ++k) {
                int idx = flatTris[node.triOffset + k];
                if (idx == srcTriIdx || idx == dstTriIdx) continue;
                const DTriangle& tri = tris[idx];
                float dist = dRayTriangleIntersect(from, dirNorm, tri.a, tri.b, tri.c);
                if (dist > EPSILON && dist < rayLen - EPSILON) {
                    return true;
                }
            }
        } else {
            for (int i = 7; i >= 0; --i) {
                int ch = node.child[i];
                if (ch >= 0 && dRayIntersectsBox(nodes[ch], from, to)) {
                    stack[sp++] = ch;
                }
            }
        }
    }
    return false;
}

__device__ __forceinline__ bool dIsRayBlocked(const DVec3& from, const DVec3& to,
                                              const DOctreeNode* __restrict__ nodes,
                                              const int* __restrict__ flatTris,
                                              const DTriangle* __restrict__ tris,
                                              int srcTriIdx, int dstTriIdx) {
    DVec3 dir = dsub(to, from);
    float rayLen = dnorm(dir);
    if (rayLen < EPSILON) return true;
    DVec3 dirNorm = ddiv(dir, rayLen);
    return dApplyToTris(from, to, dirNorm, rayLen, srcTriIdx, dstTriIdx, nodes, flatTris, tris);
}

__device__ __forceinline__ DVec3 dRandomPointInTriangle(const DTriangle& t, float u, float v) {
    if (u + v > 1.0f) {
        u = 1.0f - u;
        v = 1.0f - v;
    }
    DVec3 ab = dsub(t.b, t.a);
    DVec3 ac = dsub(t.c, t.a);
    return dadd(dadd(t.a, dscale(ab, u)), dscale(ac, v));
}

__global__ void computeKijKernel(const DTriangle* __restrict__ tris,
                                 const DOctreeNode* __restrict__ nodes,
                                 const int* __restrict__ flatTris,
                                 const uint32_t* __restrict__ randBuf,
                                 const uint8_t* __restrict__ activeMask,
                                 int batchRows, int N, int globalRowBase,
                                 int rankRowStart,
                                 float* __restrict__ kijOut) {
    constexpr int RAYS_PER_PAIR = NUM_RAYS;
    constexpr int PAIRS_PER_BLOCK = 256 / RAYS_PER_PAIR;
    __shared__ float contrib[256];

    int pairInBlock = static_cast<int>(threadIdx.x) / RAYS_PER_PAIR;
    int ray = static_cast<int>(threadIdx.x) % RAYS_PER_PAIR;
    size_t total = static_cast<size_t>(batchRows) * static_cast<size_t>(N);
    size_t pairIdx = static_cast<size_t>(blockIdx.x) * PAIRS_PER_BLOCK + pairInBlock;

    float value = ZERO;
    int i = 0, j = 0;
    bool active = false;
    if (pairIdx < total) {
        int localBatchRow = static_cast<int>(pairIdx / static_cast<size_t>(N));
        j = static_cast<int>(pairIdx % static_cast<size_t>(N));
        i = globalRowBase + localBatchRow;
        active = (activeMask[pairIdx] != 0);
    }

    if (active) {
        const DTriangle& ti = tris[i];
        const DTriangle& tj = tris[j];
        const uint32_t* rp = randBuf + pairIdx * RANDOMS_PER_PAIR;
        float u1 = __uint2float_rn(rp[ray * 4 + 0]) * INV_TWO_POW32;
        float v1 = __uint2float_rn(rp[ray * 4 + 1]) * INV_TWO_POW32;
        float u2 = __uint2float_rn(rp[ray * 4 + 2]) * INV_TWO_POW32;
        float v2 = __uint2float_rn(rp[ray * 4 + 3]) * INV_TWO_POW32;

        DVec3 pI = dRandomPointInTriangle(ti, u1, v1);
        DVec3 pJ = dRandomPointInTriangle(tj, u2, v2);

        if (!dIsRayBlocked(pI, pJ, nodes, flatTris, tris, i, j)) {
            DVec3 v = dsub(pJ, pI);
            float distSqr = dsquaredNorm(v);
            if (distSqr >= EPSILON) {
                float cosPhiI = dcosPhi(v, ti.n);
                float cosPhiJ = dcosPhi(dneg(v), tj.n);
                if (cosPhiI > ZERO && cosPhiJ > ZERO) {
                    value = (cosPhiI * cosPhiJ) / (PI * distSqr);
                }
            }
        }
    }
    contrib[threadIdx.x] = value;
    __syncthreads();

    if (ray == 0 && pairIdx < total) {
        float kij = ZERO;
        int base = pairInBlock * RAYS_PER_PAIR;
        for (int r = 0; r < RAYS_PER_PAIR; ++r) {
            kij += contrib[base + r];
        }
        float result = active ? (kij * INV_NUM_RAYS) : ZERO;
        kijOut[static_cast<size_t>(i - rankRowStart) * static_cast<size_t>(N) + j] = result;
    }
}

__global__ void simulateKernel(int t, int rowStart, int rowCount, int N,
                               const float* __restrict__ kijLocal,
                               const int* __restrict__ tauLocal,
                               const float* __restrict__ areas,
                               float* __restrict__ radB,
                               float rho, int sourceIndex, int timeOff) {
    int li = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (li >= rowCount) return;
    int i = rowStart + li;

    float sumB = ZERO;
    const size_t rowBase = static_cast<size_t>(li) * static_cast<size_t>(N);
    for (int j = 0; j < N; ++j) {
        if (i == j) continue;
        int tauij = tauLocal[rowBase + j];
        if (t < tauij) continue;
        float kij = kijLocal[rowBase + j];
        if (kij <= ZERO) continue;
        int srcTime = t - tauij;
        float radJ = radB[static_cast<size_t>(srcTime) * static_cast<size_t>(N) + j];
        if (radJ <= ZERO) continue;
        float prod = kij * areas[j];
        float capped = (ONE < prod) ? ONE : prod;
        sumB += capped * radJ;
    }

    float emission = (i == sourceIndex && t < timeOff) ? ONE : ZERO;
    radB[static_cast<size_t>(t) * static_cast<size_t>(N) + i] = rho * sumB + emission;
}

__global__ void distanceKernel(const float* __restrict__ radB,
                               int rowStart, int rowCount, int N, int T,
                               int sourceIndex,
                               float* __restrict__ distances) {
    int li = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (li >= rowCount) return;
    int i = rowStart + li;

    float maxCorr = ZERO;
    int bestT = 0;
    for (int t = 0; t < T; ++t) {
        float sum = ZERO;
        for (int tt = t; tt < T; ++tt) {
            float pB = radB[static_cast<size_t>(tt) * static_cast<size_t>(N) + i];
            float pS = radB[static_cast<size_t>(tt - t) * static_cast<size_t>(N) + sourceIndex];
            sum += pS * pB;
        }
        if (sum > maxCorr) {
            maxCorr = sum;
            bestT = t;
        }
    }
    distances[li] = WAVE_SPEED * static_cast<float>(bestT);
}

__global__ void countNonZeroKernel(const float* __restrict__ data, size_t n,
                                   unsigned long long* __restrict__ outCount) {
    __shared__ unsigned long long sdata[256];
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    unsigned long long local = 0;
    for (size_t i = idx; i < n; i += stride) {
        if (data[i] > EPSILON) local++;
    }
    sdata[threadIdx.x] = local;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(outCount, sdata[0]);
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
};

void flattenOctreeRec(const Octree& node, std::vector<DOctreeNode>& nodes,
                      std::vector<int>& flatTris) {
    int myIdx = static_cast<int>(nodes.size());
    nodes.emplace_back();
    DOctreeNode& out = nodes[myIdx];
    out.cx = node.center.x;
    out.cy = node.center.y;
    out.cz = node.center.z;
    out.hx = node.halfExtent.x;
    out.hy = node.halfExtent.y;
    out.hz = node.halfExtent.z;
    for (int i = 0; i < 8; ++i) out.child[i] = -1;
    out.triOffset = 0;
    out.triCount = 0;

    if (!node.triangleIndices.empty()) {
        out.triOffset = static_cast<int>(flatTris.size());
        out.triCount = static_cast<int>(node.triangleIndices.size());
        for (size_t idx : node.triangleIndices) flatTris.push_back(static_cast<int>(idx));
    } else {
        for (int i = 0; i < 8; ++i) {
            if (node.children[i]) {
                int childIdx = static_cast<int>(nodes.size());
                nodes[myIdx].child[i] = childIdx;
                flattenOctreeRec(*node.children[i], nodes, flatTris);
            }
        }
    }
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

bool isRayBlocked(const Vec3& from, const Vec3& to,
                  const Octree& octree,
                  size_t srcTriIdx, size_t dstTriIdx) {
    Vec3 dir = to - from;
    val_t rayLen = dir.norm();
    if (rayLen < EPSILON) return true;
    Vec3 dirNorm = dir / rayLen;

    auto apply = [&](auto&& self, const Octree& node) -> bool {
        if (!node.triangleIndices.empty()) {
            for (size_t idx : node.triangleIndices) {
                if (idx == srcTriIdx || idx == dstTriIdx) continue;
                const Triangle& tri = (*node.allTriangles)[idx];
                val_t dist = rayTriangleIntersect(from, dirNorm, tri.a, tri.b, tri.c);
                if (dist > EPSILON && dist < rayLen - EPSILON) return true;
            }
            return false;
        }
        for (int i = 0; i < 8; ++i) {
            if (node.children[i]) {
                const Octree& ch = *node.children[i];
                Vec3 d = (to - from) * 0.5f;
                Vec3 c = from + d - ch.center;
                Vec3 ad = {std::abs(d.x), std::abs(d.y), std::abs(d.z)};
                bool hit = !(std::abs(c.x) > ch.halfExtent.x + ad.x ||
                             std::abs(c.y) > ch.halfExtent.y + ad.y ||
                             std::abs(c.z) > ch.halfExtent.z + ad.z ||
                             std::abs(d.y * c.z - d.z * c.y) > ch.halfExtent.y * ad.z + ch.halfExtent.z * ad.y + EPSILON ||
                             std::abs(d.z * c.x - d.x * c.z) > ch.halfExtent.z * ad.x + ch.halfExtent.x * ad.z + EPSILON ||
                             std::abs(d.x * c.y - d.y * c.x) > ch.halfExtent.x * ad.y + ch.halfExtent.y * ad.x + EPSILON);
                if (hit && self(self, ch)) return true;
            }
        }
        return false;
    };
    return apply(apply, octree);
}

// ============================================================================
// Form Factor Computation (Kij) - host side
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
    std::vector<val_t> radB;        // Reflected radiosity (T x N matrix, host mirror)
    std::vector<val_t> distances;   // Computed distances from source

    Octree octree;                  // Spatial acceleration structure

    size_t sourceIndex;

    size_t idxTN(size_t t, size_t n) const { return t * numTriangles + n; }
};

// ============================================================================
// Initialization
// ============================================================================

void initializeSimulation(SimulationState& state, int subdivisions, size_t timesteps,
                          size_t sourceIdx, val_t reflectivity, int rank) {
    // Generate mesh
    IcosphereMesh mesh(subdivisions, 10.0f);  // Radius 10 units
    state.triangles = std::move(mesh.triangles);
    state.numTriangles = state.triangles.size();
    state.numTimesteps = timesteps;
    state.sourceIndex = sourceIdx % state.numTriangles;

    if (rank == 0) {
        printf("Generated icosphere mesh with %zu triangles\n", state.numTriangles);
        printf("Building octree...\n");
    }

    // Build octree for spatial acceleration
    state.octree.build(state.triangles);

    // Initialize areas
    state.areas.resize(state.numTriangles);
    for (size_t i = 0; i < state.numTriangles; ++i) {
        state.areas[i] = state.triangles[i].area();
    }

    // Initialize reflectivity
    state.rho.resize(state.numTriangles, reflectivity);

    // Initialize radiosity history and distances
    state.radB.resize(timesteps * state.numTriangles, ZERO);
    state.distances.resize(state.numTriangles, ZERO);

    // Set source emission (active for first half of timesteps): source index only
    // Emission is evaluated in the CUDA kernel as (i == sourceIndex && t < timesteps/2).
}

// ============================================================================
// GPU Setup Helpers
// ============================================================================

struct DeviceBuffers {
    DTriangle* tris = nullptr;
    DOctreeNode* nodes = nullptr;
    int* flatTris = nullptr;
    float* areas = nullptr;
    float* kij = nullptr;
    int* tau = nullptr;
    uint32_t* randBuf = nullptr;
    size_t randBufCap = 0;
    uint8_t* activeMask = nullptr;
    size_t activeMaskCap = 0;
    float* radB = nullptr;
    float* distances = nullptr;
};

template <typename T>
T* deviceAllocAndCopy(const std::vector<T>& host, bool copy) {
    T* ptr = nullptr;
    size_t bytes = host.size() * sizeof(T);
    if (bytes == 0) return nullptr;
    cudaMalloc(&ptr, bytes);
    if (copy) cudaMemcpy(ptr, host.data(), bytes, cudaMemcpyHostToDevice);
    return ptr;
}

void setupDeviceBuffers(const SimulationState& state, DeviceBuffers& db, int rowCount) {
    size_t N = state.numTriangles;

    std::vector<DTriangle> dtris(N);
    for (size_t i = 0; i < N; ++i) {
        const Triangle& t = state.triangles[i];
        dtris[i].a = {t.a.x, t.a.y, t.a.z};
        dtris[i].b = {t.b.x, t.b.y, t.b.z};
        dtris[i].c = {t.c.x, t.c.y, t.c.z};
        dtris[i].n = {t._normal.x, t._normal.y, t._normal.z};
    }
    db.tris = deviceAllocAndCopy(dtris, true);

    std::vector<DOctreeNode> nodes;
    std::vector<int> flatTris;
    flattenOctreeRec(state.octree, nodes, flatTris);
    db.nodes = deviceAllocAndCopy(nodes, true);
    db.flatTris = deviceAllocAndCopy(flatTris, true);

    db.areas = deviceAllocAndCopy(state.areas, true);

    size_t localMatrix = static_cast<size_t>(rowCount) * N;
    if (localMatrix > 0) {
        cudaMalloc(&db.kij, localMatrix * sizeof(float));
        cudaMemset(db.kij, 0, localMatrix * sizeof(float));
        cudaMalloc(&db.tau, localMatrix * sizeof(int));
        cudaMemset(db.tau, 0, localMatrix * sizeof(int));
    }

    size_t radSize = state.numTimesteps * N;
    if (radSize > 0) {
        cudaMalloc(&db.radB, radSize * sizeof(float));
        cudaMemset(db.radB, 0, radSize * sizeof(float));
    }
    if (rowCount > 0) {
        cudaMalloc(&db.distances, static_cast<size_t>(rowCount) * sizeof(float));
    }
}

void freeDeviceBuffers(DeviceBuffers& db) {
    if (db.tris) cudaFree(db.tris);
    if (db.nodes) cudaFree(db.nodes);
    if (db.flatTris) cudaFree(db.flatTris);
    if (db.areas) cudaFree(db.areas);
    if (db.kij) cudaFree(db.kij);
    if (db.tau) cudaFree(db.tau);
    if (db.randBuf) cudaFree(db.randBuf);
    if (db.activeMask) cudaFree(db.activeMask);
    if (db.radB) cudaFree(db.radB);
    if (db.distances) cudaFree(db.distances);
    db = DeviceBuffers{};
}

// ============================================================================
// Precomputation Phase
// ============================================================================

void computeFormFactors(SimulationState& state, DeviceBuffers& db,
                        int rank, size_t rowStart, size_t rowCount) {
    if (rank == 0) printf("Computing form factors (Kij)...\n");
    const size_t N = state.numTriangles;
    if (rowCount == 0) return;

    // Count how many non-culled pairs each row consumes (64 RNG draws per pair).
    std::vector<uint64_t> nonCulledCount(N, 0);
#pragma omp parallel for schedule(static)
    for (long long ii = 0; ii < static_cast<long long>(N); ++ii) {
        size_t i = static_cast<size_t>(ii);
        const Vec3& ni = state.triangles[i]._normal;
        uint64_t c = 0;
        for (size_t j = 0; j < N; ++j) {
            if (i == j) continue;
            if (state.triangles[j]._normal.dot(ni) > 0.99f) continue;
            c++;
        }
        nonCulledCount[i] = c;
    }

    // Advance the reference RNG to this rank's first assigned row and capture
    // the starting state for each assigned row. This reproduces the exact
    // sequential mt19937 stream of the original implementation.
    std::mt19937 master(42);
    uint64_t skipDraws = 0;
    for (size_t i = 0; i < rowStart; ++i) skipDraws += nonCulledCount[i];
    master.discard(skipDraws * static_cast<uint64_t>(RANDOMS_PER_PAIR));

    std::vector<std::mt19937> rowStates(rowCount);
    for (size_t k = 0; k < rowCount; ++k) {
        rowStates[k] = master;
        master.discard(nonCulledCount[rowStart + k] *
                       static_cast<uint64_t>(RANDOMS_PER_PAIR));
    }

    // Batch size bounded to about 64 MB of random sample buffer per rank.
    const size_t bytesPerRow = RANDOMS_PER_PAIR * sizeof(uint32_t) * N;
    size_t batchMax = (bytesPerRow > 0) ? (64ull * 1024ull * 1024ull) / bytesPerRow : rowCount;
    if (batchMax < 1) batchMax = 1;
    if (batchMax > rowCount) batchMax = rowCount;
    const size_t maxPairs = batchMax * N;

    if (db.randBufCap < maxPairs * RANDOMS_PER_PAIR) {
        if (db.randBuf) cudaFree(db.randBuf);
        db.randBufCap = maxPairs * RANDOMS_PER_PAIR;
        cudaMalloc(&db.randBuf, db.randBufCap * sizeof(uint32_t));
    }
    if (db.activeMaskCap < maxPairs) {
        if (db.activeMask) cudaFree(db.activeMask);
        db.activeMaskCap = maxPairs;
        cudaMalloc(&db.activeMask, db.activeMaskCap * sizeof(uint8_t));
    }

    std::unique_ptr<uint32_t[]> hostRand(new uint32_t[maxPairs * RANDOMS_PER_PAIR]);
    std::unique_ptr<uint8_t[]> hostMask(new uint8_t[maxPairs]);

    constexpr int threads = 256;
    for (size_t batchStart = 0; batchStart < rowCount; batchStart += batchMax) {
        size_t B = std::min(batchMax, rowCount - batchStart);
        size_t totalPairs = B * N;

#pragma omp parallel for schedule(static)
        for (long long kk = 0; kk < static_cast<long long>(B); ++kk) {
            size_t k = static_cast<size_t>(kk);
            size_t localRow = batchStart + k;
            size_t i = rowStart + localRow;
            std::mt19937 gen = rowStates[localRow];
            const Vec3& ni = state.triangles[i]._normal;

            for (size_t j = 0; j < N; ++j) {
                size_t pairIdx = k * N + j;
                if (i == j || state.triangles[j]._normal.dot(ni) > 0.99f) {
                    hostMask[pairIdx] = 0;
                    continue;
                }
                hostMask[pairIdx] = 1;
                uint32_t* dst = hostRand.get() + pairIdx * RANDOMS_PER_PAIR;
                for (int p = 0; p < RANDOMS_PER_PAIR; ++p) {
                    dst[p] = gen();
                }
            }
        }

        cudaMemcpy(db.randBuf, hostRand.get(),
                   totalPairs * RANDOMS_PER_PAIR * sizeof(uint32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(db.activeMask, hostMask.get(),
                   totalPairs * sizeof(uint8_t), cudaMemcpyHostToDevice);

        int blocks = static_cast<int>((totalPairs + 15) / 16); // 16 pairs per 256-thread block
        int globalRowBase = static_cast<int>(rowStart + batchStart);
        computeKijKernel<<<blocks, threads>>>(
            db.tris, db.nodes, db.flatTris, db.randBuf, db.activeMask,
            static_cast<int>(B), static_cast<int>(N), globalRowBase,
            static_cast<int>(rowStart), db.kij);
        cudaDeviceSynchronize();
    }

    if (rank == 0) {
        printf("  Progress: %zu/%zu triangles\n", N, N);
    }
}

void computeTimeDelays(SimulationState& state, DeviceBuffers& db,
                       size_t rowStart, size_t rowCount) {
    if (rowCount == 0) return;
    const size_t N = state.numTriangles;
    std::vector<int> tauLocal(rowCount * N, 0);

#pragma omp parallel for schedule(static)
    for (long long kk = 0; kk < static_cast<long long>(rowCount); ++kk) {
        size_t k = static_cast<size_t>(kk);
        size_t i = rowStart + k;
        for (size_t j = 0; j < N; ++j) {
            if (i == j) continue;
            tauLocal[k * N + j] = computeTau(state.triangles[i], state.triangles[j]);
        }
    }
    cudaMemcpy(db.tau, tauLocal.data(), tauLocal.size() * sizeof(int),
               cudaMemcpyHostToDevice);
}

// ============================================================================
// Simulation Phase (Wave Propagation)
// ============================================================================

void runSimulation(SimulationState& state, DeviceBuffers& db,
                   int rank, size_t rowStart, size_t rowCount,
                   const std::vector<int>& counts, const std::vector<int>& displs,
                   val_t reflectivity) {
    if (rank == 0) printf("Running wave propagation simulation...\n");
    const size_t N = state.numTriangles;
    const size_t T = state.numTimesteps;
    const int timeOff = static_cast<int>(T / 2);
    const int threads = 256;
    const int blocks = (rowCount > 0)
        ? static_cast<int>((rowCount + threads - 1) / threads) : 0;

    std::vector<float> localRow(rowCount);
    std::vector<float> fullRow(N);

    for (size_t t = 0; t < T; ++t) {
        if (rowCount > 0) {
            simulateKernel<<<blocks, threads>>>(
                static_cast<int>(t), static_cast<int>(rowStart),
                static_cast<int>(rowCount), static_cast<int>(N),
                db.kij, db.tau, db.areas, db.radB,
                reflectivity, static_cast<int>(state.sourceIndex), timeOff);
            cudaDeviceSynchronize();
            cudaMemcpy(localRow.data(),
                       db.radB + t * N + rowStart,
                       rowCount * sizeof(float), cudaMemcpyDeviceToHost);
        }

        MPI_Allgatherv(localRow.data(), static_cast<int>(rowCount), MPI_FLOAT,
                       fullRow.data(), counts.data(), displs.data(), MPI_FLOAT,
                       MPI_COMM_WORLD);

        if (N > 0) {
            std::memcpy(&state.radB[t * N], fullRow.data(), N * sizeof(float));
            cudaMemcpy(db.radB + t * N, fullRow.data(), N * sizeof(float),
                       cudaMemcpyHostToDevice);
        }

        if (rank == 0 && ((t + 1) % 10 == 0 || t + 1 == T)) {
            printf("  Timestep %zu/%zu\n", t + 1, T);
        }
    }
}

// ============================================================================
// Distance Computation (Cross-Correlation)
// ============================================================================

void computeDistances(SimulationState& state, DeviceBuffers& db,
                      size_t rowStart, size_t rowCount,
                      const std::vector<int>& counts, const std::vector<int>& displs) {
    const size_t N = state.numTriangles;
    const size_t T = state.numTimesteps;
    const int threads = 256;
    const int blocks = (rowCount > 0)
        ? static_cast<int>((rowCount + threads - 1) / threads) : 0;

    std::vector<float> localDist(rowCount);
    if (rowCount > 0) {
        distanceKernel<<<blocks, threads>>>(
            db.radB, static_cast<int>(rowStart), static_cast<int>(rowCount),
            static_cast<int>(N), static_cast<int>(T),
            static_cast<int>(state.sourceIndex), db.distances);
        cudaDeviceSynchronize();
        cudaMemcpy(localDist.data(), db.distances,
                   rowCount * sizeof(float), cudaMemcpyDeviceToHost);
    }

    std::vector<float> fullDist(N);
    MPI_Allgatherv(localDist.data(), static_cast<int>(rowCount), MPI_FLOAT,
                   fullDist.data(), counts.data(), displs.data(), MPI_FLOAT,
                   MPI_COMM_WORLD);
    if (N > 0) {
        std::memcpy(state.distances.data(), fullDist.data(), N * sizeof(float));
    }
}

// ============================================================================
// Validation
// ============================================================================

bool validateResults(const SimulationState& state, unsigned long long nonZeroKij) {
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
    printf("  Non-zero form factors: %llu/%zu (%.2f%%)\n",
           nonZeroKij, state.numTriangles * state.numTriangles,
           100.0f * static_cast<double>(nonZeroKij) /
               static_cast<double>(state.numTriangles * state.numTriangles));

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
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    MPI_Comm nodeComm = MPI_COMM_WORLD;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &nodeComm);
    int nodeSize = 1, localRank = 0;
    MPI_Comm_size(nodeComm, &nodeSize);
    MPI_Comm_rank(nodeComm, &localRank);

    if (!getenv("OMP_NUM_THREADS")) {
        int procs = omp_get_num_procs();
        int t = procs / (nodeSize > 0 ? nodeSize : 1);
        if (t < 1) t = 1;
        omp_set_num_threads(t);
    }

    int deviceCount = 1;
    cudaGetDeviceCount(&deviceCount);
    if (deviceCount < 1) deviceCount = 1;
    int device = localRank % deviceCount;
    cudaSetDevice(device);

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
            if (rank == 0) printUsage(argv[0]);
            MPI_Comm_free(&nodeComm);
            MPI_Finalize();
            return 0;
        } else {
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Comm_free(&nodeComm);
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

    // Initialize
    SimulationState state;
    initializeSimulation(state, subdivisions, static_cast<size_t>(timesteps),
                         static_cast<size_t>(sourceIdx), reflectivity, rank);

    const size_t N = state.numTriangles;
    const size_t base = N / static_cast<size_t>(size);
    const size_t rem = N % static_cast<size_t>(size);
    size_t rowStart = 0, rowCount = 0;
    std::vector<int> counts(size), displs(size);
    {
        size_t off = 0;
        for (int r = 0; r < size; ++r) {
            size_t c = base + (static_cast<size_t>(r) < rem ? 1 : 0);
            counts[r] = static_cast<int>(c);
            displs[r] = static_cast<int>(off);
            if (r == rank) {
                rowStart = off;
                rowCount = c;
            }
            off += c;
        }
    }

    DeviceBuffers db;
    setupDeviceBuffers(state, db, static_cast<int>(rowCount));

    if (rank == 0) printf("\n");

    // Precomputation
    MPI_Barrier(MPI_COMM_WORLD);
    auto startPre = std::chrono::high_resolution_clock::now();

    if (rank == 0) printf("Computing time delays (Tau)...\n");
    computeTimeDelays(state, db, rowStart, rowCount);
    computeFormFactors(state, db, rank, rowStart, rowCount);

    MPI_Barrier(MPI_COMM_WORLD);
    auto endPre = std::chrono::high_resolution_clock::now();
    auto preDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endPre - startPre).count();
    MPI_Allreduce(MPI_IN_PLACE, &preDuration, 1, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Precomputation time: %ld ms\n", preDuration);
        printf("\n");
    }

    // Simulation
    MPI_Barrier(MPI_COMM_WORLD);
    auto startSim = std::chrono::high_resolution_clock::now();

    runSimulation(state, db, rank, rowStart, rowCount, counts, displs, reflectivity);

    MPI_Barrier(MPI_COMM_WORLD);
    auto endSim = std::chrono::high_resolution_clock::now();
    auto simDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endSim - startSim).count();
    MPI_Allreduce(MPI_IN_PLACE, &simDuration, 1, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Simulation time: %ld ms\n", simDuration);
        printf("\n");
    }

    // Distance computation
    MPI_Barrier(MPI_COMM_WORLD);
    auto startDist = std::chrono::high_resolution_clock::now();

    if (rank == 0) printf("Computing distances via cross-correlation...\n");
    computeDistances(state, db, rowStart, rowCount, counts, displs);

    MPI_Barrier(MPI_COMM_WORLD);
    auto endDist = std::chrono::high_resolution_clock::now();
    auto distDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endDist - startDist).count();
    MPI_Allreduce(MPI_IN_PLACE, &distDuration, 1, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);

    if (rank == 0) {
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
    }

    // Print results for external validation
    if (printResults && rank == 0) {
        // Convert distances to double for output
        std::vector<double> distData(state.distances.begin(), state.distances.end());
        print_results(distData, "Distances");
    }

    // Validation
    int validationOk = 1;
    if (validate) {
        unsigned long long localNonZero = 0;
        if (rowCount > 0) {
            unsigned long long* dCount = nullptr;
            cudaMalloc(&dCount, sizeof(unsigned long long));
            cudaMemset(dCount, 0, sizeof(unsigned long long));
            size_t localEntries = rowCount * N;
            int blocks = static_cast<int>((localEntries + 255) / 256);
            if (blocks > 65535) blocks = 65535;
            if (blocks < 1) blocks = 1;
            countNonZeroKernel<<<blocks, 256>>>(db.kij, localEntries, dCount);
            cudaDeviceSynchronize();
            cudaMemcpy(&localNonZero, dCount, sizeof(unsigned long long),
                       cudaMemcpyDeviceToHost);
            cudaFree(dCount);
        }
        unsigned long long totalNonZero = 0;
        MPI_Reduce(&localNonZero, &totalNonZero, 1, MPI_UNSIGNED_LONG_LONG,
                   MPI_SUM, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            if (!validateResults(state, totalNonZero)) validationOk = 0;
        } else {
            validationOk = 1;
        }
        // Propagate validation result from rank 0
        MPI_Bcast(&validationOk, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }

    freeDeviceBuffers(db);
    MPI_Comm_free(&nodeComm);
    MPI_Finalize();
    return (validate && !validationOk) ? 1 : 0;
}
