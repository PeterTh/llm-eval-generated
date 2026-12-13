/**
 * Room Response Simulation Benchmark (CUDA)
 *
 * Parallelized version of the sequential radiosity room simulation.
 * All three computational phases run unconditionally on the GPU:
 *  1. Form factors (Kij) + time delays (Tau): one thread per (i,j) pair,
 *     16 visibility rays per pair against the (flattened) octree, with a
 *     deterministic per-pair RNG stream (independent of scheduling).
 *  2. Wave propagation: one tiled warp per receiver row per timestep,
 *     weights/tau staged cooperatively through shared memory.
 *  3. Distances: one thread per (triangle, lag) cross-correlation,
 *     followed by a per-triangle argmax.
 * Mesh generation and octree construction remain on the host (they are
 * O(N log N) setup); the octree is flattened into arrays for traversal.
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
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "../common/results_output.hpp"

#define CUDA_CHECK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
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
// Vector and Triangle Types (host mesh generation / octree construction)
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
        Vec3 ab = b - a;
        Vec3 ac = c - a;
        return 0.5f * ab.cross(ac).norm();
    }
};

// ============================================================================
// Triangle-Box Overlap Test (for octree construction, host)
// ============================================================================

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

// ============================================================================
// Octree for Spatial Acceleration (host construction, flattened for GPU)
// ============================================================================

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
};

// ============================================================================
// Mesh Generation: Icosphere (host)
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
// GPU data structures
// ============================================================================

struct PackedTri {
    float ax, ay, az;       // vertex a
    float e1x, e1y, e1z;    // b - a
    float e2x, e2y, e2z;    // c - a
    float nx, ny, nz;       // normal
    float cx, cy, cz;       // center
    float area;
};

struct OctNode {
    float center[3];
    float half[3];
    int firstChild;   // valid if triCount == 0
    int childCount;
    int firstTri;     // valid if triCount > 0
    int triCount;     // >0 => leaf
};

struct Entry {
    float w;   // min(kij * area_j, 1)
    int tau;
};

struct GpuCtx {
    PackedTri* tris = nullptr;
    OctNode*   nodes = nullptr;
    int*       octIdx = nullptr;
    float*     kij = nullptr;
    Entry*     entries = nullptr;
    float*     rho = nullptr;
    float*     radE = nullptr;
    float*     radB = nullptr;
    float*     corr = nullptr;
    int        numNodes = 0;
};

// ============================================================================
// Device helpers
// ============================================================================

// Deterministic per-pair RNG: splitmix64 seeding of xorshift64*, so each
// (i,j) pair owns an independent stream regardless of thread scheduling.
__device__ __forceinline__ uint64_t seedFromPair(uint64_t pairIdx) {
    uint64_t z = pairIdx + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return z | 1ULL;
}

__device__ __forceinline__ float nextFloat(uint64_t& s) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    uint64_t r = s * 0x2545F4914F6CDD1DULL;
    return (float)(r >> 40) * (1.0f / 16777216.0f);  // top 24 bits in [0,1)
}

// Segment vs AABB separating-axis test, identical to Octree::rayIntersectsBox.
__device__ __forceinline__ bool segIntersectsBox(const OctNode& node,
                                               float px, float py, float pz,
                                               float qx, float qy, float qz) {
    float dx = (qx - px) * 0.5f, dy = (qy - py) * 0.5f, dz = (qz - pz) * 0.5f;
    float cx = px + dx - node.center[0];
    float cy = py + dy - node.center[1];
    float cz = pz + dz - node.center[2];
    float adx = fabsf(dx), ady = fabsf(dy), adz = fabsf(dz);
    float hx = node.half[0], hy = node.half[1], hz = node.half[2];
    if (fabsf(cx) > hx + adx) return false;
    if (fabsf(cy) > hy + ady) return false;
    if (fabsf(cz) > hz + adz) return false;
    if (fabsf(dy * cz - dz * cy) > hy * adz + hz * ady + EPSILON) return false;
    if (fabsf(dz * cx - dx * cz) > hz * adx + hx * adz + EPSILON) return false;
    if (fabsf(dx * cy - dy * cx) > hx * ady + hy * adx + EPSILON) return false;
    return true;
}

// Moller-Trumbore, identical semantics to rayTriangleIntersect.
__device__ __forceinline__ float rayTriIntersect(float ox, float oy, float oz,
                                               float dx, float dy, float dz,
                                               const PackedTri& t) {
    float pvx = dy * t.e2z - dz * t.e2y;
    float pvy = dz * t.e2x - dx * t.e2z;
    float pvz = dx * t.e2y - dy * t.e2x;
    float det = t.e1x * pvx + t.e1y * pvy + t.e1z * pvz;
    if (fabsf(det) < EPSILON) return 3.4028235e38f;
    float invDet = 1.0f / det;
    float tvx = ox - t.ax, tvy = oy - t.ay, tvz = oz - t.az;
    float u = (tvx * pvx + tvy * pvy + tvz * pvz) * invDet;
    if (u < 0.0f || u > 1.0f) return 3.4028235e38f;
    float qvx = tvy * t.e1z - tvz * t.e1y;
    float qvy = tvz * t.e1x - tvx * t.e1z;
    float qvz = tvx * t.e1y - tvy * t.e1x;
    float v = (dx * qvx + dy * qvy + dz * qvz) * invDet;
    if (v < 0.0f || u + v > 1.0f) return 3.4028235e38f;
    return (t.e2x * qvx + t.e2y * qvy + t.e2z * qvz) * invDet;
}

// Octree traversal: true if any candidate triangle blocks segment p->q.
__device__ __forceinline__ bool isBlocked(const PackedTri* tris, const OctNode* nodes,
                                        const int* octIdx,
                                        float px, float py, float pz,
                                        float qx, float qy, float qz,
                                        float rayLen, int srcIdx, int dstIdx, int numTris) {
    float invLen = 1.0f / rayLen;
    float dx = (qx - px) * invLen, dy = (qy - py) * invLen, dz = (qz - pz) * invLen;
    float lim = rayLen - EPSILON;
    // Octree depth is <= 7 here (halving from the fixed 20-unit room until
    // the <0.5 leaf-size stop), so a 64-entry DFS stack is ample; the
    // guard falls back to a full scan if it ever filled.
    int stack[64];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        const OctNode& node = nodes[stack[--sp]];
        if (node.triCount > 0) {
            for (int k = 0; k < node.triCount; ++k) {
                int ti = octIdx[node.firstTri + k];
                if (ti == srcIdx || ti == dstIdx) continue;
                float dist = rayTriIntersect(px, py, pz, dx, dy, dz, tris[ti]);
                if (dist > EPSILON && dist < lim) return true;
            }
        } else {
            int first = node.firstChild;
            int cnt = node.childCount;
            for (int c = 0; c < cnt; ++c) {
                int ci = first + c;
                if (segIntersectsBox(nodes[ci], px, py, pz, qx, qy, qz)) {
                    if (sp < 64) { stack[sp++] = ci; }
                    else {
                        for (int t2 = 0; t2 < numTris; ++t2) {
                            if (t2 == srcIdx || t2 == dstIdx) continue;
                            float d2 = rayTriIntersect(px, py, pz, dx, dy, dz, tris[t2]);
                            if (d2 > EPSILON && d2 < lim) return true;
                        }
                        return false;
                    }
                }
            }
        }
    }
    return false;
}

// ============================================================================
// Kernel 1: form factors + time delays (one thread per pair)
// ============================================================================

__global__ void __launch_bounds__(256)
pairKernel(const PackedTri* __restrict__ tris,
           const OctNode* __restrict__ nodes,
           const int* __restrict__ octIdx,
           float* __restrict__ kijOut,
           Entry* __restrict__ entries,
           int N) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= N || j >= N) return;
    size_t idx = (size_t)i * (size_t)N + (size_t)j;
    if (i == j) {
        kijOut[idx] = ZERO;
        entries[idx] = {ZERO, 0};
        return;
    }
    PackedTri ti = tris[i];
    PackedTri tj = tris[j];

    float cdx = ti.cx - tj.cx, cdy = ti.cy - tj.cy, cdz = ti.cz - tj.cz;
    float distC = sqrtf(cdx * cdx + cdy * cdy + cdz * cdz);
    int tau = (int)ceilf(distC * INV_WAVE_SPEED);

    float kij = ZERO;
    float ndot = ti.nx * tj.nx + ti.ny * tj.ny + ti.nz * tj.nz;
    if (ndot <= 0.99f) {
        uint64_t state = seedFromPair((uint64_t)i * (uint64_t)N + (uint64_t)j);
        for (int r = 0; r < NUM_RAYS; ++r) {
            float uI = nextFloat(state), vI = nextFloat(state);
            if (uI + vI > 1.0f) { uI = 1.0f - uI; vI = 1.0f - vI; }
            float uJ = nextFloat(state), vJ = nextFloat(state);
            if (uJ + vJ > 1.0f) { uJ = 1.0f - uJ; vJ = 1.0f - vJ; }

            float pIx = ti.ax + ti.e1x * uI + ti.e2x * vI;
            float pIy = ti.ay + ti.e1y * uI + ti.e2y * vI;
            float pIz = ti.az + ti.e1z * uI + ti.e2z * vI;
            float pJx = tj.ax + tj.e1x * uJ + tj.e2x * vJ;
            float pJy = tj.ay + tj.e1y * uJ + tj.e2y * vJ;
            float pJz = tj.az + tj.e1z * uJ + tj.e2z * vJ;

            float vx = pJx - pIx, vy = pJy - pIy, vz = pJz - pIz;
            float distSqr = vx * vx + vy * vy + vz * vz;
            if (distSqr < EPSILON) continue;

            // Cosine tests first: a non-positive cosine contributes zero
            // regardless of occlusion, so the (expensive) visibility
            // traversal can be skipped (same result as the original order).
            float sI = vx * ti.nx + vy * ti.ny + vz * ti.nz;
            if (sI <= ZERO) continue;
            float sJ = -(vx * tj.nx + vy * tj.ny + vz * tj.nz);
            if (sJ <= ZERO) continue;

            float rayLen = sqrtf(distSqr);
            if (isBlocked(tris, nodes, octIdx, pIx, pIy, pIz, pJx, pJy, pJz,
                          rayLen, i, j, N)) continue;

            float invLen = 1.0f / rayLen;
            float cosI = sI * invLen;
            float cosJ = sJ * invLen;
            kij += (cosI * cosJ) / (PI * distSqr);
        }
        kij *= INV_NUM_RAYS;
    }
    kijOut[idx] = kij;
    float w = kij * tj.area;
    entries[idx] = {w < ONE ? w : ONE, tau};
}

// ============================================================================
// Kernel 2: wave propagation, one timestep (warp per row, shared-memory tile)
// ============================================================================

__global__ void __launch_bounds__(256)
simKernel(const Entry* __restrict__ entries,
          const float* __restrict__ radE,
          float* __restrict__ radB,
          const float* __restrict__ rho,
          int N, int t) {
    constexpr int TILE_I = 8;    // rows per block (one warp each)
    constexpr int TILE_J = 256;  // columns per tile
    __shared__ Entry tile[TILE_I][TILE_J];

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int i = (int)blockIdx.x * TILE_I + warp;
    float rowSum = ZERO;

    for (int jTile = 0; jTile < N; jTile += TILE_J) {
        for (int k = (int)threadIdx.x; k < TILE_I * TILE_J; k += (int)blockDim.x) {
            int il = k >> 8;
            int jl = k & 255;
            int ii = (int)blockIdx.x * TILE_I + il;
            int jj = jTile + jl;
            tile[il][jl] = (ii < N && jj < N) ? entries[(size_t)ii * N + jj] : Entry{ZERO, 0};
        }
        __syncthreads();

        if (i < N) {
            float partial = ZERO;
            for (int jl = lane; jl < TILE_J; jl += 32) {
                int jj = jTile + jl;
                if (jj >= N) break;
                Entry e = tile[warp][jl];
                if (e.w <= ZERO) continue;
                if (e.tau > t) continue;
                float radJ = radB[(size_t)(t - e.tau) * N + jj];
                if (radJ <= ZERO) continue;
                partial += e.w * radJ;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                partial += __shfl_down_sync(0xffffffffu, partial, off);
            if (lane == 0) rowSum += partial;
        }
        __syncthreads();
    }

    if (i < N && lane == 0) {
        radB[(size_t)t * N + i] = rho[i] * rowSum + radE[(size_t)t * N + i];
    }
}

// ============================================================================
// Kernel 3: cross-correlation (one thread per (triangle, lag)) + argmax
// ============================================================================

__global__ void __launch_bounds__(256)
corrKernel(const float* __restrict__ radB, float* __restrict__ corr,
           int N, int T, int src) {
    int lag = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= N || lag >= T) return;
    float sum = ZERO;
    for (int tt = lag; tt < T; ++tt) {
        sum += radB[(size_t)(tt - lag) * N + src] * radB[(size_t)tt * N + i];
    }
    corr[(size_t)i * T + lag] = sum;
}

__global__ void __launch_bounds__(256)
bestKernel(const float* __restrict__ corr, float* __restrict__ distances,
           int N, int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float maxCorr = ZERO;
    int bestT = 0;
    for (int t = 0; t < T; ++t) {
        float s = corr[(size_t)i * T + t];
        if (s > maxCorr) { maxCorr = s; bestT = t; }
    }
    distances[i] = WAVE_SPEED * (float)bestT;
}

// ============================================================================
// Simulation state (host mirrors for output / validation)
// ============================================================================

struct SimulationState {
    size_t numTriangles;
    size_t numTimesteps;
    std::vector<Triangle> triangles;
    std::vector<val_t> areas;
    std::vector<val_t> rho;
    std::vector<val_t> kij;
    std::vector<val_t> radE;
    std::vector<val_t> radB;
    std::vector<val_t> distances;
    Octree octree;
    GpuCtx gpu;
    size_t sourceIndex;
    size_t idxTN(size_t t, size_t n) const { return t * numTriangles + n; }
};

// Flatten the host octree: children of a node occupy a contiguous slot
// range [firstChild, firstChild+childCount); leaf triangle indices are
// concatenated into `indices`.
static void flattenOctree(const Octree& root, std::vector<OctNode>& nodes,
                          std::vector<int>& indices) {
    nodes.clear();
    indices.clear();
    std::function<int(const Octree&)> emit = [&](const Octree& node) -> int {
        int myIdx = (int)nodes.size();
        OctNode out{};
        out.center[0] = node.center.x; out.center[1] = node.center.y; out.center[2] = node.center.z;
        out.half[0] = node.halfExtent.x; out.half[1] = node.halfExtent.y; out.half[2] = node.halfExtent.z;
        out.firstChild = -1; out.childCount = 0; out.firstTri = -1; out.triCount = 0;
        nodes.push_back(out);
        if (!node.triangleIndices.empty()) {
            nodes[myIdx].firstTri = (int)indices.size();
            nodes[myIdx].triCount = (int)node.triangleIndices.size();
            for (size_t ti : node.triangleIndices) indices.push_back((int)ti);
            return myIdx;
        }
        int existing = 0;
        for (int c = 0; c < 8; ++c) if (node.children[c]) ++existing;
        int base = (int)nodes.size();
        nodes[myIdx].firstChild = base;
        nodes[myIdx].childCount = existing;
        for (int c = 0; c < existing; ++c) nodes.push_back(OctNode{});
        int slot = base;
        for (int c = 0; c < 8; ++c) {
            if (!node.children[c]) continue;
            int childIdx = emit(*node.children[c]);
            // emit() appended the child at the back; relocate it into its
            // reserved contiguous slot (its own child pointers stay valid).
            if (childIdx != slot) {
                nodes[slot] = nodes[childIdx];
                nodes[childIdx] = OctNode{};
            }
            ++slot;
        }
        return myIdx;
    };
    emit(root);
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
    state.sourceIndex = sourceIdx % state.numTriangles;

    printf("Generated icosphere mesh with %zu triangles\n", state.numTriangles);
    printf("Building octree...\n");
    state.octree.build(state.triangles);

    state.areas.resize(state.numTriangles);
    for (size_t i = 0; i < state.numTriangles; ++i)
        state.areas[i] = state.triangles[i].area();

    state.rho.assign(state.numTriangles, reflectivity);
    state.kij.assign(state.numTriangles * state.numTriangles, ZERO);
    state.radE.assign(timesteps * state.numTriangles, ZERO);
    state.radB.assign(timesteps * state.numTriangles, ZERO);
    state.distances.assign(state.numTriangles, ZERO);

    size_t timeOff = timesteps / 2;
    for (size_t t = 0; t < timeOff; ++t)
        state.radE[state.idxTN(t, state.sourceIndex)] = 1.0f;

    // ---- Upload geometry / octree / time-series state to the GPU ----
    CUDA_CHECK(cudaSetDevice(0));
    const int N = (int)state.numTriangles;
    const int T = (int)timesteps;
    GpuCtx& g = state.gpu;

    std::vector<PackedTri> packed(N);
    for (int i = 0; i < N; ++i) {
        const Triangle& tr = state.triangles[i];
        PackedTri& p = packed[i];
        p.ax = tr.a.x; p.ay = tr.a.y; p.az = tr.a.z;
        p.e1x = tr.b.x - tr.a.x; p.e1y = tr.b.y - tr.a.y; p.e1z = tr.b.z - tr.a.z;
        p.e2x = tr.c.x - tr.a.x; p.e2y = tr.c.y - tr.a.y; p.e2z = tr.c.z - tr.a.z;
        p.nx = tr._normal.x; p.ny = tr._normal.y; p.nz = tr._normal.z;
        Vec3 c = tr.center();
        p.cx = c.x; p.cy = c.y; p.cz = c.z;
        p.area = state.areas[i];
    }
    CUDA_CHECK(cudaMalloc(&g.tris, (size_t)N * sizeof(PackedTri)));
    CUDA_CHECK(cudaMemcpy(g.tris, packed.data(), (size_t)N * sizeof(PackedTri), cudaMemcpyHostToDevice));

    std::vector<OctNode> flatNodes;
    std::vector<int> flatIdx;
    flattenOctree(state.octree, flatNodes, flatIdx);
    g.numNodes = (int)flatNodes.size();
    CUDA_CHECK(cudaMalloc(&g.nodes, flatNodes.size() * sizeof(OctNode)));
    CUDA_CHECK(cudaMemcpy(g.nodes, flatNodes.data(), flatNodes.size() * sizeof(OctNode), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&g.octIdx, flatIdx.size() * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(g.octIdx, flatIdx.data(), flatIdx.size() * sizeof(int), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMalloc(&g.rho, (size_t)N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(g.rho, state.rho.data(), (size_t)N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&g.radE, (size_t)T * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(g.radE, state.radE.data(), (size_t)T * N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&g.radB, (size_t)T * N * sizeof(float)));
    CUDA_CHECK(cudaMemset(g.radB, 0, (size_t)T * N * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&g.kij, (size_t)N * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g.entries, (size_t)N * N * sizeof(Entry)));
    CUDA_CHECK(cudaMalloc(&g.corr, (size_t)N * T * sizeof(float)));
}

// ============================================================================
// Precomputation phase (Tau + form factors, single fused GPU kernel)
// ============================================================================

void computeFormFactorsAndDelays(SimulationState& state) {
    printf("Computing time delays (Tau) and form factors (Kij)...\n");
    const int N = (int)state.numTriangles;
    GpuCtx& g = state.gpu;
    dim3 block(32, 8);
    dim3 grid((N + block.x - 1) / block.x, (N + block.y - 1) / block.y);
    pairKernel<<<grid, block>>>(g.tris, g.nodes, g.octIdx, g.kij, g.entries, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(state.kij.data(), g.kij,
                          (size_t)N * N * sizeof(float), cudaMemcpyDeviceToHost));
    printf("  Progress: %zu/%zu triangles\n", state.numTriangles, state.numTriangles);
}

// ============================================================================
// Simulation phase (wave propagation)
// ============================================================================

void runSimulation(SimulationState& state) {
    printf("Running wave propagation simulation...\n");
    const int N = (int)state.numTriangles;
    const int T = (int)state.numTimesteps;
    GpuCtx& g = state.gpu;
    int blocks = (N + 7) / 8;
    for (int t = 0; t < T; ++t) {
        simKernel<<<blocks, 256>>>(g.entries, g.radE, g.radB, g.rho, N, t);
        if ((t + 1) % 10 == 0 || t + 1 == T) {
            CUDA_CHECK(cudaDeviceSynchronize());
            printf("  Timestep %d/%d\n", t + 1, T);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(state.radB.data(), g.radB,
                          (size_t)T * N * sizeof(float), cudaMemcpyDeviceToHost));
}

// ============================================================================
// Distance computation (cross-correlation)
// ============================================================================

void computeDistances(SimulationState& state) {
    printf("Computing distances via cross-correlation...\n");
    const int N = (int)state.numTriangles;
    const int T = (int)state.numTimesteps;
    GpuCtx& g = state.gpu;
    float* dDist = nullptr;
    CUDA_CHECK(cudaMalloc(&dDist, (size_t)N * sizeof(float)));

    dim3 block(32, 8);
    dim3 grid((T + block.x - 1) / block.x, (N + block.y - 1) / block.y);
    corrKernel<<<grid, block>>>(g.radB, g.corr, N, T, (int)state.sourceIndex);
    CUDA_CHECK(cudaGetLastError());
    int b2 = (N + 255) / 256;
    bestKernel<<<b2, 256>>>(g.corr, dDist, N, T);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(state.distances.data(), dDist,
                          (size_t)N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(dDist));
}

// ============================================================================
// Validation / hash (host, unchanged semantics)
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
    computeFormFactorsAndDelays(state);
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
        if (!validateResults(state)) {
            return 1;
        }
    }
    return 0;
}
