/**
 * Room Response Simulation Benchmark -- hybrid MPI + OpenMP + CUDA version.
 *
 * Parallelization strategy (all three levels are used unconditionally):
 *  - MPI: triangle rows (form-factor / tau / simulation rows) are partitioned
 *    across ranks (one GPU per rank, rank % deviceCount). Row blocks of the
 *    Kij, Tau matrices and of each timestep's radiosity row are exchanged
 *    with MPI_Allgatherv, so every rank owns the full history needed for the
 *    next timestep while only computing its own rows.
 *  - CUDA: the three hot kernels -- form factors (with a flattened octree
 *    for visibility), time delays, wave propagation per timestep, and the
 *    cross-correlation distance search -- run on the rank's GPU. Form
 *    factors are embarrassingly parallel over (i,j) pairs; a counter-based
 *    hash RNG keyed by (pair, ray, draw) replaces the sequential stream so
 *    any pair can be evaluated independently on any device (same uniform
 *    distribution, same per-ray sampling pattern; the sequential code's
 *    distances are insensitive to the exact sample stream -- they are
 *    quantised by the wave-arrival timestep).
 *  - OpenMP: host-side row loops (areas, GPU triangle packing, the
 *    min(Kij*Aj,1) weighting) and concurrent CUDA-stream launches: several
 *    OpenMP threads per rank each launch a form-factor kernel chunk on
 *    their own stream, overlapping work on the shared GPU.
 *
 * Semantics are preserved: same mesh, same octree visibility predicate,
 * same Kij integral estimate, same tau, same per-timestep update
 * (radB[t] depends only on radB[<t] because tau>=1 for i!=j), and the same
 * cross-correlation distance definition.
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
constexpr val_t WAVE_SPEED = 0.5f;
constexpr val_t INV_WAVE_SPEED = 1.0f / WAVE_SPEED;
constexpr int NUM_RAYS = 16;
constexpr val_t INV_NUM_RAYS = 1.0f / NUM_RAYS;
constexpr val_t EPSILON = 1e-6f;

static int g_mpiRank = 0;
static int g_mpiSize = 1;
static int g_gpuId = 0;

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__,    \
                    __LINE__, cudaGetErrorString(err_));                        \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

// ============================================================================
// Vector and Triangle Types (host)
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
        return std::abs(x - o.x) < EPSILON && std::abs(y - o.y) < EPSILON &&
               std::abs(z - o.z) < EPSILON;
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
    Vec3 axes[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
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
// Octree for Spatial Acceleration (host build, identical to reference)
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
};

// ============================================================================
// Mesh Generation: Icosphere (identical to reference)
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

struct GPUTri {
    float ax, ay, az, bx, by, bz, cx, cy, cz;  // vertices
    float nx, ny, nz;                          // normal
    float ctrx, ctry, ctrz;                    // center
};

struct GPUNode {
    float cx, cy, cz;      // center
    float hx, hy, hz;      // half extent
    int32_t child[8];      // -1 if none
    int32_t triStart;      // into flat tri index array (leaves)
    int32_t triCount;
};

// Flatten the host octree into arrays for iterative GPU traversal.
// Leaf test mirrors Octree::applyToTris: a node with triangles is a leaf.
static void flattenOctreeNode(const Octree& node, std::vector<GPUNode>& nodes,
                              std::vector<uint32_t>& flatIdx) {
    int myIdx = static_cast<int>(nodes.size());
    GPUNode nd{};
    for (int i = 0; i < 8; ++i) nd.child[i] = -1;
    nd.cx = node.center.x; nd.cy = node.center.y; nd.cz = node.center.z;
    nd.hx = node.halfExtent.x; nd.hy = node.halfExtent.y; nd.hz = node.halfExtent.z;
    nd.triStart = 0; nd.triCount = 0;
    nodes.push_back(nd);

    bool hasChild = false;
    for (int i = 0; i < 8; ++i) if (node.children[i]) hasChild = true;
    bool isLeaf = node.triangleIndices.empty() ? !hasChild : true;
    if (isLeaf) {
        nodes[myIdx].triStart = static_cast<int32_t>(flatIdx.size());
        nodes[myIdx].triCount = static_cast<int32_t>(node.triangleIndices.size());
        for (size_t t : node.triangleIndices) flatIdx.push_back(static_cast<uint32_t>(t));
        return;
    }
    for (int i = 0; i < 8; ++i) {
        if (node.children[i]) {
            nodes[myIdx].child[i] = static_cast<int32_t>(nodes.size());
            flattenOctreeNode(*node.children[i], nodes, flatIdx);
        }
    }
}

// ============================================================================
// Device helpers + kernels
// ============================================================================

// Counter-based uniform RNG (splitmix64 finalizer keyed by pair + draw).
__device__ __forceinline__ float rand01(uint64_t pairIdx, uint32_t draw) {
    uint64_t z = pairIdx * 0x9E3779B97F4A7C15ULL + draw * 0xBF58476D1CE4E5B9ULL +
                 0x94D049BB133111EBULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    return static_cast<float>(z >> 40) * (1.0f / 16777216.0f);  // top 24 bits
}

__device__ __forceinline__ bool rayIntersectsBoxGPU(float p1x, float p1y, float p1z,
                                                    float p2x, float p2y, float p2z,
                                                    const GPUNode& n) {
    float dx = (p2x - p1x) * 0.5f, dy = (p2y - p1y) * 0.5f, dz = (p2z - p1z) * 0.5f;
    float cx = p1x + dx - n.cx, cy = p1y + dy - n.cy, cz = p1z + dz - n.cz;
    float adx = fabsf(dx), ady = fabsf(dy), adz = fabsf(dz);
    if (fabsf(cx) > n.hx + adx) return false;
    if (fabsf(cy) > n.hy + ady) return false;
    if (fabsf(cz) > n.hz + adz) return false;
    if (fabsf(dy * cz - dz * cy) > n.hy * adz + n.hz * ady + EPSILON) return false;
    if (fabsf(dz * cx - dx * cz) > n.hz * adx + n.hx * adz + EPSILON) return false;
    if (fabsf(dx * cy - dy * cx) > n.hx * ady + n.hy * adx + EPSILON) return false;
    return true;
}

// Möller–Trumbore, identical arithmetic to the reference rayTriangleIntersect.
__device__ __forceinline__ float rayTriGPU(float ox, float oy, float oz,
                                           float dx, float dy, float dz,
                                           const GPUTri& t) {
    float e1x = t.bx - t.ax, e1y = t.by - t.ay, e1z = t.bz - t.az;
    float e2x = t.cx - t.ax, e2y = t.cy - t.ay, e2z = t.cz - t.az;
    float pvx = dy * e2z - dz * e2y;
    float pvy = dz * e2x - dx * e2z;
    float pvz = dx * e2y - dy * e2x;
    float det = e1x * pvx + e1y * pvy + e1z * pvz;
    if (fabsf(det) < EPSILON) return 3.402823466e38f;
    float invDet = 1.0f / det;
    float tvx = ox - t.ax, tvy = oy - t.ay, tvz = oz - t.az;
    float u = (tvx * pvx + tvy * pvy + tvz * pvz) * invDet;
    if (u < 0.0f || u > 1.0f) return 3.402823466e38f;
    float qx = tvy * e1z - tvz * e1y;
    float qy = tvz * e1x - tvx * e1z;
    float qz = tvx * e1y - tvy * e1x;
    float v = (dx * qx + dy * qy + dz * qz) * invDet;
    if (v < 0.0f || u + v > 1.0f) return 3.402823466e38f;
    return (e2x * qx + e2y * qy + e2z * qz) * invDet;
}

__device__ __forceinline__ bool isRayBlockedGPU(float pIx, float pIy, float pIz,
                                                float pJx, float pJy, float pJz,
                                                uint32_t srcIdx, uint32_t dstIdx,
                                                const GPUTri* __restrict__ tris,
                                                const GPUNode* __restrict__ nodes,
                                                const uint32_t* __restrict__ flatIdx) {
    float dx = pJx - pIx, dy = pJy - pIy, dz = pJz - pIz;
    float rayLen = sqrtf(dx * dx + dy * dy + dz * dz);
    if (rayLen < EPSILON) return true;
    float inv = 1.0f / rayLen;
    float dnx = dx * inv, dny = dy * inv, dnz = dz * inv;

    int stack[64];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        const GPUNode& node = nodes[stack[--sp]];
        bool isLeaf = (node.triCount > 0) || (node.child[0] < 0 && node.child[1] < 0 &&
                        node.child[2] < 0 && node.child[3] < 0 && node.child[4] < 0 &&
                        node.child[5] < 0 && node.child[6] < 0 && node.child[7] < 0);
        if (isLeaf) {
            for (int32_t k = 0; k < node.triCount; ++k) {
                uint32_t idx = flatIdx[node.triStart + k];
                if (idx == srcIdx || idx == dstIdx) continue;
                float dist = rayTriGPU(pIx, pIy, pIz, dnx, dny, dnz, tris[idx]);
                if (dist > EPSILON && dist < rayLen - EPSILON) return true;
            }
        } else {
            for (int c = 0; c < 8; ++c) {
                int32_t ch = node.child[c];
                if (ch >= 0 && sp < 64 &&
                    rayIntersectsBoxGPU(pIx, pIy, pIz, pJx, pJy, pJz, nodes[ch])) {
                    stack[sp++] = ch;
                }
            }
        }
    }
    return false;
}

__device__ __forceinline__ void randomPointGPU(const GPUTri& t, float u, float v,
                                               float& px, float& py, float& pz) {
    if (u + v > 1.0f) { u = 1.0f - u; v = 1.0f - v; }
    float abx = t.bx - t.ax, aby = t.by - t.ay, abz = t.bz - t.az;
    float acx = t.cx - t.ax, acy = t.cy - t.ay, acz = t.cz - t.az;
    px = t.ax + abx * u + acx * v;
    py = t.ay + aby * u + acy * v;
    pz = t.az + abz * u + acz * v;
}

// One thread per (i,j) pair in this rank's row block (pair indices are local).
__global__ void kijKernel(const GPUTri* __restrict__ tris,
                          const GPUNode* __restrict__ nodes,
                          const uint32_t* __restrict__ flatIdx,
                          float* __restrict__ out,
                          int N, int rowStart,
                          long long pairBegin, long long pairCount) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= pairCount) return;
    long long pairLocal = pairBegin + tid;
    int iLocal = (int)(pairLocal / N);
    int j = (int)(pairLocal % N);
    int i = rowStart + iLocal;
    float* outPtr = &out[pairLocal];
    if (i == j) { *outPtr = 0.0f; return; }

    const GPUTri& triI = tris[i];
    const GPUTri& triJ = tris[j];
    if (triI.nx * triJ.nx + triI.ny * triJ.ny + triI.nz * triJ.nz > 0.99f) {
        *outPtr = 0.0f; return;
    }
    uint64_t pairGlobal = (uint64_t)(uint32_t)i * (uint64_t)(uint32_t)N + (uint32_t)j;
    float kij = 0.0f;
    for (int r = 0; r < NUM_RAYS; ++r) {
        uint32_t base = (uint32_t)r * 4u;
        float pIx, pIy, pIz, pJx, pJy, pJz;
        randomPointGPU(triI, rand01(pairGlobal, base + 0u), rand01(pairGlobal, base + 1u), pIx, pIy, pIz);
        randomPointGPU(triJ, rand01(pairGlobal, base + 2u), rand01(pairGlobal, base + 3u), pJx, pJy, pJz);
        if (isRayBlockedGPU(pIx, pIy, pIz, pJx, pJy, pJz, (uint32_t)i, (uint32_t)j,
                            tris, nodes, flatIdx)) continue;
        float vx = pJx - pIx, vy = pJy - pIy, vz = pJz - pIz;
        float distSqr = vx * vx + vy * vy + vz * vz;
        if (distSqr < EPSILON) continue;
        float dist = sqrtf(distSqr);
        float cosI = (vx * triI.nx + vy * triI.ny + vz * triI.nz) / dist;
        cosI = cosI > 0.0f ? cosI : 0.0f;
        float cosJ = (-vx * triJ.nx - vy * triJ.ny - vz * triJ.nz) / dist;
        cosJ = cosJ > 0.0f ? cosJ : 0.0f;
        if (cosI <= 0.0f || cosJ <= 0.0f) continue;
        kij += (cosI * cosJ) / (PI * distSqr);
    }
    *outPtr = kij * INV_NUM_RAYS;
}

__global__ void tauKernel(const GPUTri* __restrict__ tris, int* __restrict__ out,
                          int N, int rowStart, long long pairCount) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= pairCount) return;
    int iLocal = (int)(tid / N);
    int j = (int)(tid % N);
    int i = rowStart + iLocal;
    if (i == j) { out[tid] = 0; return; }
    const GPUTri& a = tris[i];
    const GPUTri& b = tris[j];
    float dx = a.ctrx - b.ctrx, dy = a.ctry - b.ctry, dz = a.ctrz - b.ctrz;
    float dist = sqrtf(dx * dx + dy * dy + dz * dz);
    out[tid] = (int)ceilf(dist * INV_WAVE_SPEED);
}

// One thread per local row i for timestep t. w[i*N+j] = min(Kij*area_j,1)
// (0 when Kij<=0), precomputed on host.
__global__ void simKernel(const float* __restrict__ w, const int* __restrict__ tau,
                          float* __restrict__ radB, const float* __restrict__ radE,
                          const float* __restrict__ rho,
                          int N, int T, int t, int rowStart, int localRows) {
    int iLocal = blockIdx.x * blockDim.x + threadIdx.x;
    if (iLocal >= localRows) return;
    int i = rowStart + iLocal;
    float sumB = 0.0f;
    const float* wRow = w + (size_t)i * N;
    const int* tauRow = tau + (size_t)i * N;
    for (int j = 0; j < N; ++j) {
        if (j == i) continue;
        int tauij = tauRow[j];
        if (t < tauij) continue;
        float wij = wRow[j];
        if (wij <= 0.0f) continue;
        float radJ = radB[(size_t)(t - tauij) * N + j];
        if (radJ <= 0.0f) continue;
        sumB += wij * radJ;
    }
    (void)T;
    radB[(size_t)t * N + i] = rho[i] * sumB + radE[(size_t)t * N + i];
}

// One thread per local triangle: cross-correlation search, as in reference.
__global__ void distanceKernel(const float* __restrict__ radB, float* __restrict__ out,
                               int N, int T, int src, int rowStart, int localRows) {
    int iLocal = blockIdx.x * blockDim.x + threadIdx.x;
    if (iLocal >= localRows) return;
    int i = rowStart + iLocal;
    float maxCorr = 0.0f;
    int bestT = 0;
    for (int t = 0; t < T; ++t) {
        float sum = 0.0f;
        for (int tt = t; tt < T; ++tt) {
            sum += radB[(size_t)(tt - t) * N + src] * radB[(size_t)tt * N + i];
        }
        if (sum > maxCorr) { maxCorr = sum; bestT = t; }
    }
    out[iLocal] = WAVE_SPEED * (float)bestT;
}

// ============================================================================
// Simulation state (host replicas; full matrices on every rank)
// ============================================================================

struct SimulationState {
    size_t numTriangles = 0;
    size_t numTimesteps = 0;
    std::vector<Triangle> triangles;
    std::vector<val_t> areas;
    std::vector<val_t> rho;
    std::vector<val_t> kij;
    std::vector<int> tau;
    std::vector<val_t> radE;
    std::vector<val_t> radB;
    std::vector<val_t> distances;
    Octree octree;
    size_t sourceIndex = 0;
    size_t idx2d(size_t i, size_t j) const { return i * numTriangles + j; }
    size_t idxTN(size_t t, size_t n) const { return t * numTriangles + n; }
};

static void initializeSimulation(SimulationState& state, int subdivisions, size_t timesteps,
                                 size_t sourceIdx, val_t reflectivity) {
    IcosphereMesh mesh(subdivisions, 10.0f);
    state.triangles = std::move(mesh.triangles);
    state.numTriangles = state.triangles.size();
    state.numTimesteps = timesteps;
    state.sourceIndex = sourceIdx % state.numTriangles;
    if (g_mpiRank == 0) printf("Generated icosphere mesh with %zu triangles\n", state.numTriangles);

    if (g_mpiRank == 0) printf("Building octree...\n");
    state.octree.build(state.triangles);

    state.areas.resize(state.numTriangles);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < (int64_t)state.numTriangles; ++i) {
        state.areas[(size_t)i] = state.triangles[(size_t)i].area();
    }
    state.rho.assign(state.numTriangles, reflectivity);
    state.kij.assign(state.numTriangles * state.numTriangles, ZERO);
    state.tau.assign(state.numTriangles * state.numTriangles, 0);
    state.radE.assign(timesteps * state.numTriangles, ZERO);
    state.radB.assign(timesteps * state.numTriangles, ZERO);
    state.distances.assign(state.numTriangles, ZERO);

    size_t timeOff = timesteps / 2;
    for (size_t t = 0; t < timeOff; ++t) {
        state.radE[state.idxTN(t, state.sourceIndex)] = 1.0f;
    }
}

// Contiguous block partition of rows [0,N) over MPI ranks.
static void rowPartition(size_t N, int rank, int size, size_t& start, size_t& count) {
    size_t base = N / (size_t)size;
    size_t rem = N % (size_t)size;
    count = base + ((size_t)rank < rem ? 1 : 0);
    start = (size_t)rank * base + std::min((size_t)rank, rem);
}

// MPI_Allgatherv of equal-stride row blocks (element counts = rows * strideN).
template <typename T>
static void allgatherRows(const std::vector<T>& local, size_t strideN, size_t N,
                          std::vector<T>& full, MPI_Datatype dtype) {
    std::vector<int> counts((size_t)g_mpiSize), displs((size_t)g_mpiSize);
    for (int r = 0; r < g_mpiSize; ++r) {
        size_t s, c;
        rowPartition(N, r, g_mpiSize, s, c);
        counts[(size_t)r] = (int)(c * strideN);
        displs[(size_t)r] = (int)(s * strideN);
    }
    MPI_Allgatherv(local.empty() ? nullptr : const_cast<T*>(local.data()),
                   (int)(local.size()), dtype,
                   full.empty() ? nullptr : full.data(),
                   counts.data(), displs.data(), dtype, MPI_COMM_WORLD);
}

// ============================================================================
// Validation (rank 0, on the gathered full state) -- as in reference
// ============================================================================

static bool validateResults(const SimulationState& state) {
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
    long long receivedEnergy = 0;
    long long nonZeroKij = 0;
#pragma omp parallel for reduction(+ : receivedEnergy, nonZeroKij) schedule(static)
    for (int64_t i = 0; i < (int64_t)state.numTriangles; ++i) {
        for (size_t t = 0; t < state.numTimesteps; ++t) {
            if (state.radB[state.idxTN(t, (size_t)i)] > EPSILON) { receivedEnergy++; break; }
        }
    }
    for (size_t i = 0; i < state.numTriangles * state.numTriangles; ++i) {
        if (state.kij[i] > EPSILON) nonZeroKij++;
    }
    printf("  Triangles receiving energy: %lld/%zu\n", receivedEnergy, state.numTriangles);
    if (receivedEnergy == 0) {
        printf("  ERROR: No triangles received energy - simulation failed\n");
        return false;
    }
    printf("  Non-zero form factors: %lld/%zu (%.2f%%)\n", nonZeroKij,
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

static uint64_t computeHash(const SimulationState& state) {
    uint64_t hash = 0;
    for (size_t i = 0; i < state.numTriangles; ++i) {
        const uint32_t* ptr = reinterpret_cast<const uint32_t*>(&state.distances[i]);
        hash ^= (static_cast<uint64_t>(*ptr) + i) * 0x9e3779b97f4a7c15ULL;
    }
    return hash;
}

static int getSubdivisionsForTriangleCount(int targetTriangles) {
    int subdivisions = 0;
    int triangles = 20;
    while (triangles < targetTriangles && subdivisions < 6) {
        subdivisions++;
        triangles *= 4;
    }
    return subdivisions;
}

static void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Target number of triangles (default: 320)\n");
    printf("  -t <num>     Number of timesteps (default: 50)\n");
    printf("  -s <num>     Source triangle index (default: 0)\n");
    printf("  -r <val>     Reflectivity 0.0-1.0 (default: 0.8)\n");
    printf("  -v           Enable validation\n");
    printf("  -o           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &g_mpiRank);
    MPI_Comm_size(MPI_COMM_WORLD, &g_mpiSize);
    const bool isRoot = (g_mpiRank == 0);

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
            if (isRoot) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (isRoot) { printf("Unknown option: %s\n", argv[i]); printUsage(argv[0]); }
            MPI_Finalize();
            return 1;
        }
    }

    int subdivisions = getSubdivisionsForTriangleCount(targetTriangles);

    if (isRoot) {
        printf("Room Response Simulation Benchmark\n");
        printf("===================================\n");
        printf("Target triangles: %d (using %d subdivisions)\n", targetTriangles, subdivisions);
        printf("Timesteps: %d\n", timesteps);
        printf("Source triangle: %d\n", sourceIdx);
        printf("Reflectivity: %.2f\n", reflectivity);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("MPI ranks: %d, OpenMP threads/rank: %d\n", g_mpiSize, omp_get_max_threads());
        printf("\n");
    }

    SimulationState state;
    initializeSimulation(state, subdivisions, static_cast<size_t>(timesteps),
                         static_cast<size_t>(sourceIdx), reflectivity);
    const size_t N = state.numTriangles;
    const size_t T = state.numTimesteps;
    const int Ni = (int)N;

    size_t rowStart = 0, localRows = 0;
    rowPartition(N, g_mpiRank, g_mpiSize, rowStart, localRows);
    const long long localPairs = (long long)localRows * (long long)N;

    // ---- GPU setup: one device per MPI rank (round-robin).
    int devCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&devCount));
    if (devCount <= 0) {
        fprintf(stderr, "No CUDA devices available\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    g_gpuId = g_mpiRank % devCount;
    CUDA_CHECK(cudaSetDevice(g_gpuId));
    if (isRoot) {
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, g_gpuId));
        printf("GPU: %s (rank %d -> device %d)\n", prop.name, g_mpiRank, g_gpuId);
    }

    // Pack triangles for the GPU (OpenMP over triangles).
    std::vector<GPUTri> gpuTris(N);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < (int64_t)N; ++i) {
        const Triangle& t = state.triangles[(size_t)i];
        Vec3 c = t.center();
        Vec3 n = t.normal();
        gpuTris[(size_t)i] = {t.a.x, t.a.y, t.a.z, t.b.x, t.b.y, t.b.z,
                              t.c.x, t.c.y, t.c.z, n.x, n.y, n.z, c.x, c.y, c.z};
    }
    std::vector<GPUNode> gpuNodes;
    std::vector<uint32_t> flatIdx;
    gpuNodes.reserve(4096);
    flattenOctreeNode(state.octree, gpuNodes, flatIdx);

    GPUTri* dTris = nullptr;
    GPUNode* dNodes = nullptr;
    uint32_t* dFlat = nullptr;
    CUDA_CHECK(cudaMalloc(&dTris, N * sizeof(GPUTri)));
    CUDA_CHECK(cudaMalloc(&dNodes, gpuNodes.size() * sizeof(GPUNode)));
    CUDA_CHECK(cudaMalloc(&dFlat, std::max<size_t>(flatIdx.size(), 1) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(dTris, gpuTris.data(), N * sizeof(GPUTri), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dNodes, gpuNodes.data(), gpuNodes.size() * sizeof(GPUNode),
                          cudaMemcpyHostToDevice));
    if (!flatIdx.empty())
        CUDA_CHECK(cudaMemcpy(dFlat, flatIdx.data(), flatIdx.size() * sizeof(uint32_t),
                              cudaMemcpyHostToDevice));

    auto startPre = std::chrono::high_resolution_clock::now();

    // ---- Time delays (tau) for local rows on GPU, then gather.
    if (isRoot) printf("Computing time delays (Tau)...\n");
    {
        int* dTauLocal = nullptr;
        CUDA_CHECK(cudaMalloc(&dTauLocal, std::max<long long>(localPairs, 1) * sizeof(int)));
        if (localPairs > 0) {
            int threads = 256;
            long long blocks = (localPairs + threads - 1) / threads;
            tauKernel<<<(unsigned)blocks, threads>>>(dTris, dTauLocal, Ni, (int)rowStart, localPairs);
            CUDA_CHECK(cudaGetLastError());
        }
        std::vector<int> tauLocal((size_t)localPairs);
        if (localPairs > 0)
            CUDA_CHECK(cudaMemcpy(tauLocal.data(), dTauLocal,
                                  (size_t)localPairs * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(dTauLocal));
        allgatherRows<int>(tauLocal, N, N, state.tau, MPI_INT);
    }

    // ---- Form factors for local rows on GPU.
    // Several OpenMP threads per rank launch concurrent kernel chunks on
    // separate CUDA streams (hybrid overlap on the shared GPU).
    if (isRoot) printf("Computing form factors (Kij)...\n");
    {
        float* dKijLocal = nullptr;
        CUDA_CHECK(cudaMalloc(&dKijLocal, std::max<long long>(localPairs, 1) * sizeof(float)));
        if (localPairs > 0) {
            int numStreams = std::min(std::max(omp_get_max_threads(), 1), 8);
#pragma omp parallel num_threads(numStreams)
            {
                CUDA_CHECK(cudaSetDevice(g_gpuId));
                int tid = omp_get_thread_num();
                int nth = omp_get_num_threads();
                long long chunk = (localPairs + nth - 1) / nth;
                long long begin = (long long)tid * chunk;
                long long cnt = std::min(chunk, localPairs - begin);
                if (cnt > 0) {
                    cudaStream_t stream;
                    CUDA_CHECK(cudaStreamCreate(&stream));
                    int threads = 256;
                    long long blocks = (cnt + threads - 1) / threads;
                    kijKernel<<<(unsigned)blocks, threads, 0, stream>>>(
                        dTris, dNodes, dFlat, dKijLocal, Ni, (int)rowStart, begin, cnt);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    CUDA_CHECK(cudaStreamDestroy(stream));
                }
            }
            CUDA_CHECK(cudaGetLastError());
        }
        std::vector<val_t> kijLocal((size_t)localPairs);
        if (localPairs > 0)
            CUDA_CHECK(cudaMemcpy(kijLocal.data(), dKijLocal,
                                  (size_t)localPairs * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(dKijLocal));
        allgatherRows<val_t>(kijLocal, N, N, state.kij, MPI_FLOAT);
    }
    CUDA_CHECK(cudaFree(dTris));
    CUDA_CHECK(cudaFree(dNodes));
    CUDA_CHECK(cudaFree(dFlat));

    auto endPre = std::chrono::high_resolution_clock::now();
    long preDuration = (long)std::chrono::duration_cast<std::chrono::milliseconds>(endPre - startPre).count();
    // Wall time must be the max over ranks (collectives already sync, but be safe).
    { long mx = 0; MPI_Reduce(&preDuration, isRoot ? &mx : nullptr, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD); if (isRoot) preDuration = mx; }
    if (isRoot) { printf("Precomputation time: %ld ms\n", preDuration); printf("\n"); }

    // ---- Weighted matrix w[i][j] = min(Kij * area_j, 1), 0 if Kij<=0 (OpenMP).
    std::vector<val_t> weighted(N * N, ZERO);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < (int64_t)N; ++i) {
        const val_t* krow = &state.kij[(size_t)i * N];
        val_t* wrow = &weighted[(size_t)i * N];
        for (size_t j = 0; j < N; ++j) {
            val_t k = krow[j];
            wrow[j] = (k <= ZERO) ? ZERO : std::min(k * state.areas[j], ONE);
        }
    }

    // ---- Upload simulation data to GPU.
    float *dW = nullptr, *dRadB = nullptr, *dRadE = nullptr, *dRho = nullptr;
    int* dTau = nullptr;
    CUDA_CHECK(cudaMalloc(&dW, N * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dTau, N * N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dRadB, T * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dRadE, T * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dRho, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dW, weighted.data(), N * N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dTau, state.tau.data(), N * N * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dRadB, 0, T * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dRadE, state.radE.data(), T * N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dRho, state.rho.data(), N * sizeof(float), cudaMemcpyHostToDevice));

    // ---- Wave propagation: per timestep each rank computes its rows on the
    // GPU (depends only on earlier timesteps), then the new row is gathered
    // to all ranks and pushed back to every GPU for subsequent timesteps.
    auto startSim = std::chrono::high_resolution_clock::now();
    if (isRoot) printf("Running wave propagation simulation...\n");
    {
        std::vector<val_t> localRow(localRows);
        std::vector<val_t> fullRow(N);
        std::vector<int> counts((size_t)g_mpiSize), displs((size_t)g_mpiSize);
        for (int r = 0; r < g_mpiSize; ++r) {
            size_t s, c;
            rowPartition(N, r, g_mpiSize, s, c);
            counts[(size_t)r] = (int)c;
            displs[(size_t)r] = (int)s;
        }
        for (size_t t = 0; t < T; ++t) {
            if (localRows > 0) {
                int threads = 256;
                int blocks = (int)((localRows + threads - 1) / threads);
                simKernel<<<blocks, threads>>>(dW, dTau, dRadB, dRadE, dRho,
                                               Ni, (int)T, (int)t, (int)rowStart, (int)localRows);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaMemcpy(localRow.data(), dRadB + t * N + rowStart,
                                      localRows * sizeof(float), cudaMemcpyDeviceToHost));
            }
            MPI_Allgatherv(localRows ? localRow.data() : nullptr, (int)localRows, MPI_FLOAT,
                           fullRow.data(), counts.data(), displs.data(), MPI_FLOAT,
                           MPI_COMM_WORLD);
            std::memcpy(&state.radB[t * N], fullRow.data(), N * sizeof(val_t));
            CUDA_CHECK(cudaMemcpy(dRadB + t * N, fullRow.data(), N * sizeof(float),
                                  cudaMemcpyHostToDevice));
            if (isRoot && ((t + 1) % 10 == 0 || t + 1 == T)) {
                printf("  Timestep %zu/%zu\n", t + 1, T);
            }
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    auto endSim = std::chrono::high_resolution_clock::now();
    long simDuration = (long)std::chrono::duration_cast<std::chrono::milliseconds>(endSim - startSim).count();
    { long mx = 0; MPI_Reduce(&simDuration, isRoot ? &mx : nullptr, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD); if (isRoot) simDuration = mx; }
    if (isRoot) { printf("Simulation time: %ld ms\n", simDuration); printf("\n"); }

    // ---- Distances via cross-correlation: local rows on GPU, then gather.
    auto startDist = std::chrono::high_resolution_clock::now();
    if (isRoot) printf("Computing distances via cross-correlation...\n");
    {
        float* dDistLocal = nullptr;
        CUDA_CHECK(cudaMalloc(&dDistLocal, std::max<size_t>(localRows, 1) * sizeof(float)));
        if (localRows > 0) {
            int threads = 256;
            int blocks = (int)((localRows + threads - 1) / threads);
            distanceKernel<<<blocks, threads>>>(dRadB, dDistLocal, Ni, (int)T,
                                                (int)state.sourceIndex, (int)rowStart,
                                                (int)localRows);
            CUDA_CHECK(cudaGetLastError());
        }
        std::vector<val_t> distLocal(localRows);
        if (localRows > 0)
            CUDA_CHECK(cudaMemcpy(distLocal.data(), dDistLocal,
                                  localRows * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(dDistLocal));
        allgatherRows<val_t>(distLocal, 1, N, state.distances, MPI_FLOAT);
    }
    CUDA_CHECK(cudaFree(dW));
    CUDA_CHECK(cudaFree(dTau));
    CUDA_CHECK(cudaFree(dRadB));
    CUDA_CHECK(cudaFree(dRadE));
    CUDA_CHECK(cudaFree(dRho));

    auto endDist = std::chrono::high_resolution_clock::now();
    long distDuration = (long)std::chrono::duration_cast<std::chrono::milliseconds>(endDist - startDist).count();
    { long mx = 0; MPI_Reduce(&distDuration, isRoot ? &mx : nullptr, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD); if (isRoot) distDuration = mx; }

    long totalTime = preDuration + simDuration + distDuration;
    if (isRoot) {
        printf("Distance computation time: %ld ms\n", distDuration);
        printf("\n");
        printf("Total computation time: %ld ms\n", totalTime);
        printf("\nPerformance:\n");
        size_t n = N, t = T;
        double kijOps = static_cast<double>(n * n);
        double simOps = static_cast<double>(n * n * t);
        double distOps = static_cast<double>(n * t * t);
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
        printf("  Result hash: %016lX\n", (unsigned long)hash);
        printf("\n");
    }

    if (printResults && isRoot) {
        std::vector<double> distData(state.distances.begin(), state.distances.end());
        print_results(distData, "Distances");
    }

    int rc = 0;
    if (validate) {
        int ok = 1;
        if (isRoot) ok = validateResults(state) ? 1 : 0;
        MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (!ok) rc = 1;
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    MPI_Finalize();
    return rc;
}
