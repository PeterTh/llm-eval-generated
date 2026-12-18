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
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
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
// CUDA Support: Device Types, Kernels, and Exact MT19937 Stream
// ============================================================================

#define CUDA_CHECK(call) do { \
    cudaError_t _err = (call); \
    if (_err != cudaSuccess) { \
        fprintf(stderr, "CUDA error: %s at %s:%d\n", cudaGetErrorString(_err), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

// Bit-exact MT19937 stream matching std::mt19937 + uniform_real_distribution<float>
static inline void mtTwistBlock(uint32_t* m) {
    for (int i = 0; i < 227; ++i) {
        uint32_t y = (m[i] & 0x80000000u) | (m[i + 1] & 0x7fffffffu);
        m[i] = m[i + 397] ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
    }
    for (int i = 227; i < 623; ++i) {
        uint32_t y = (m[i] & 0x80000000u) | (m[i + 1] & 0x7fffffffu);
        m[i] = m[i - 227] ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
    }
    uint32_t y = (m[623] & 0x80000000u) | (m[0] & 0x7fffffffu);
    m[623] = m[396] ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
}

static inline uint32_t mtTemper(uint32_t y) {
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= y >> 18;
    return y;
}

struct HostMT19937 {
    uint32_t st[624];
    int idx;

    explicit HostMT19937(uint32_t seed = 42) { init(seed); }

    void init(uint32_t seed) {
        st[0] = seed;
        for (int i = 1; i < 624; ++i) {
            st[i] = 1812433253u * (st[i - 1] ^ (st[i - 1] >> 30)) + static_cast<uint32_t>(i);
        }
        idx = 624;
    }

    void twist() {
        mtTwistBlock(st);
        idx = 0;
    }

    inline uint32_t next() {
        if (idx >= 624) twist();
        uint32_t y = st[idx++];
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        y ^= y >> 18;
        return y;
    }

    inline void fill(size_t n, float* __restrict__ out) {
        while (n) {
            if (idx >= 624) twist();
            size_t k = static_cast<size_t>(624 - idx);
            if (k > n) k = n;
            const uint32_t* p = st + idx;
            for (size_t q = 0; q < k; ++q) {
                uint32_t y = p[q];
                y ^= y >> 11;
                y ^= (y << 7) & 0x9d2c5680u;
                y ^= (y << 15) & 0xefc60000u;
                y ^= y >> 18;
                out[q] = static_cast<float>(y) * (1.0f / 4294967296.0f);
            }
            idx += static_cast<int>(k);
            out += k;
            n -= k;
        }
    }
};

struct RngPool {
    int nthreads;
    std::vector<std::thread> threads;
    std::mutex mtx;
    std::condition_variable cvStart;
    std::condition_variable cvDone;
    uint64_t epoch = 0;
    int pending = 0;
    bool stopping = false;

    const uint32_t* startStates = nullptr;
    const int* bStart = nullptr;
    const int* bEnd = nullptr;
    uint32_t idx0 = 0;
    size_t L = 0;
    float* out = nullptr;

    explicit RngPool(int n) : nthreads(n) {
        threads.reserve(nthreads);
        for (int t = 0; t < nthreads; ++t) {
            threads.emplace_back([this, t]() { worker(t); });
        }
    }

    ~RngPool() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stopping = true;
            ++epoch;
        }
        cvStart.notify_all();
        for (auto& th : threads) th.join();
    }

    void worker(int tid) {
        uint64_t seen = 0;
        uint32_t st[624];
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mtx);
                cvStart.wait(lk, [&]() { return epoch != seen || stopping; });
                if (stopping) return;
                seen = epoch;
            }

            const int bs = bStart[tid];
            const int be = bEnd[tid];
            const uint32_t idx = idx0;
            const size_t Llocal = L;
            float* outlocal = out;
            std::memcpy(st, startStates + static_cast<size_t>(tid) * 624, sizeof(st));

            for (int b = bs; b < be; ++b) {
                long long base = static_cast<long long>(b) * 624 - static_cast<long long>(idx);
                long long ps = base < 0 ? 0 : base;
                long long pe = base + 624;
                if (pe > static_cast<long long>(Llocal)) pe = static_cast<long long>(Llocal);
                if (ps < pe) {
                    int o = static_cast<int>(static_cast<long long>(idx) + ps -
                                             static_cast<long long>(b) * 624);
                    int cnt = static_cast<int>(pe - ps);
                    float* dst = outlocal + ps;
                    for (int k = 0; k < cnt; ++k) {
                        dst[k] = static_cast<float>(mtTemper(st[o + k])) * (1.0f / 4294967296.0f);
                    }
                }
                if (b + 1 < be) mtTwistBlock(st);
            }

            {
                std::lock_guard<std::mutex> lk(mtx);
                if (--pending == 0) cvDone.notify_one();
            }
        }
    }

    void run(uint32_t idx0_, size_t L_, float* out_,
             const uint32_t* startStates_, const int* bStart_, const int* bEnd_) {
        {
            std::lock_guard<std::mutex> lk(mtx);
            idx0 = idx0_;
            L = L_;
            out = out_;
            startStates = startStates_;
            bStart = bStart_;
            bEnd = bEnd_;
            pending = nthreads;
            ++epoch;
        }
        cvStart.notify_all();
        std::unique_lock<std::mutex> lk(mtx);
        cvDone.wait(lk, [&]() { return pending == 0; });
    }
};

struct DVec3 {
    float x, y, z;

    __host__ __device__ __forceinline__ DVec3() : x(0), y(0), z(0) {}
    __host__ __device__ __forceinline__ DVec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}

    __host__ __device__ __forceinline__ DVec3 operator+(const DVec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    __host__ __device__ __forceinline__ DVec3 operator-(const DVec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    __host__ __device__ __forceinline__ DVec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    __host__ __device__ __forceinline__ DVec3 operator/(float s) const { return {x / s, y / s, z / s}; }
    __host__ __device__ __forceinline__ DVec3 operator-() const { return {-x, -y, -z}; }

    __host__ __device__ __forceinline__ float dot(const DVec3& o) const { return x * o.x + y * o.y + z * o.z; }
    __host__ __device__ __forceinline__ DVec3 cross(const DVec3& o) const {
        return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
    }
    __host__ __device__ __forceinline__ float squaredNorm() const { return x * x + y * y + z * z; }
    __host__ __device__ __forceinline__ float norm() const { return sqrtf(squaredNorm()); }
};

struct DTri {
    DVec3 a, e1, e2, n, center;
};

struct DNode {
    float cx, cy, cz;
    float hx, hy, hz;
    int triStart;
    int triCount;
    int child[8];
};

constexpr float FLT_MAX_VAL = 3.4028234663852886e+38f;

__device__ __forceinline__ bool dRayIntersectsBox(const DNode& node, const DVec3& p1, const DVec3& p2) {
    DVec3 d = (p2 - p1) * 0.5f;
    DVec3 c = p1 + d - DVec3(node.cx, node.cy, node.cz);
    DVec3 ad = {fabsf(d.x), fabsf(d.y), fabsf(d.z)};

    if (fabsf(c.x) > node.hx + ad.x) return false;
    if (fabsf(c.y) > node.hy + ad.y) return false;
    if (fabsf(c.z) > node.hz + ad.z) return false;

    if (fabsf(d.y * c.z - d.z * c.y) > node.hy * ad.z + node.hz * ad.y + EPSILON) return false;
    if (fabsf(d.z * c.x - d.x * c.z) > node.hz * ad.x + node.hx * ad.z + EPSILON) return false;
    if (fabsf(d.x * c.y - d.y * c.x) > node.hx * ad.y + node.hy * ad.x + EPSILON) return false;

    return true;
}

__device__ __forceinline__ float dRayTriangleIntersect(const DVec3& orig, const DVec3& dir,
                                                       const DTri& tr) {
    const DVec3& v0 = tr.a;
    const DVec3& e1 = tr.e1;
    const DVec3& e2 = tr.e2;
    DVec3 pvec = dir.cross(e2);
    float det = e1.dot(pvec);

    if (fabsf(det) < EPSILON) return FLT_MAX_VAL;

    float invDet = 1.0f / det;
    DVec3 tvec = orig - v0;
    float u = tvec.dot(pvec) * invDet;
    if (u < 0.0f || u > 1.0f) return FLT_MAX_VAL;

    DVec3 qvec = tvec.cross(e1);
    float v = dir.dot(qvec) * invDet;
    if (v < 0.0f || u + v > 1.0f) return FLT_MAX_VAL;

    return e2.dot(qvec) * invDet;
}

__device__ __forceinline__ DVec3 dRandomPointInTriangle(const DTri& t, float u, float v) {
    if (u + v > 1.0f) {
        u = 1.0f - u;
        v = 1.0f - v;
    }
    return t.a + t.e1 * u + t.e2 * v;
}

__device__ __forceinline__ float dCosPhi(const DVec3& v, const DVec3& normal) {
    float vNorm = v.norm();
    if (vNorm <= EPSILON) return ZERO;
    float c = v.dot(normal) / vNorm;
    return c > ZERO ? c : ZERO;
}

__global__ void tauKernel(const DTri* __restrict__ tris, int* __restrict__ tau, int N) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y;
    if (j >= N || i >= N) return;
    size_t idx = static_cast<size_t>(i) * N + j;
    if (i == j) {
        tau[idx] = 0;
        return;
    }
    DVec3 d = tris[i].center - tris[j].center;
    float dist = d.norm();
    tau[idx] = static_cast<int>(ceilf(dist * INV_WAVE_SPEED));
}

__device__ __forceinline__ bool dRayBlocked(const DTri* tris,
                                            const DNode* nodes,
                                            const uint32_t* nodeTriIdx,
                                            const DVec3& p1, const DVec3& p2,
                                            uint32_t srcIdx, uint32_t dstIdx,
                                            const DVec3& v, float rayLen) {
    DVec3 dirNorm = v / rayLen;

    int nodeStack[8];
    unsigned char childStack[8];
    int depth = 0;
    nodeStack[0] = 0;
    childStack[0] = 0;

    while (depth >= 0) {
        const DNode& node = nodes[nodeStack[depth]];
        if (node.triCount > 0) {
            for (int k = 0; k < node.triCount; ++k) {
                uint32_t idx = nodeTriIdx[node.triStart + k];
                if (idx == srcIdx || idx == dstIdx) continue;
                const DTri& tr = tris[idx];
                float dist = dRayTriangleIntersect(p1, dirNorm, tr);
                if (dist > EPSILON && dist < rayLen - EPSILON) return true;
            }
            --depth;
            continue;
        }

        int ci = childStack[depth];
        bool descended = false;
        while (ci < 8) {
            int ch = node.child[ci++];
            childStack[depth] = ci;
            if (ch >= 0 && dRayIntersectsBox(nodes[ch], p1, p2)) {
                ++depth;
                nodeStack[depth] = ch;
                childStack[depth] = 0;
                descended = true;
                break;
            }
        }
        if (!descended) --depth;
    }
    return false;
}

__global__ void kijKernel(const DTri* __restrict__ tris,
                          const DNode* __restrict__ nodes,
                          const uint32_t* __restrict__ nodeTriIdx,
                          const uint32_t* __restrict__ pairCodes,
                          const float* __restrict__ randData,
                          float* __restrict__ kij,
                          uint32_t numPairs, int N) {
    uint32_t gtid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t p = gtid >> 4;
    uint32_t r = gtid & 15u;
    bool active = (p < numPairs);

    float contrib = ZERO;
    uint32_t code = 0;
    uint32_t i = 0, j = 0;

    if (active) {
        code = pairCodes[p];
        i = code >> 16;
        j = code & 0xffffu;
        const DTri& triI = tris[i];
        const DTri& triJ = tris[j];
        const float4 rr = *reinterpret_cast<const float4*>(randData + static_cast<size_t>(p) * 64 + r * 4);

        DVec3 pI = dRandomPointInTriangle(triI, rr.x, rr.y);
        DVec3 pJ = dRandomPointInTriangle(triJ, rr.z, rr.w);

        DVec3 v = pJ - pI;
        float rayLen = v.norm();
        if (rayLen >= EPSILON) {
            if (!dRayBlocked(tris, nodes, nodeTriIdx, pI, pJ, i, j, v, rayLen)) {
                float distSqr = v.squaredNorm();
                if (distSqr >= EPSILON) {
                    float cosPhiI = dCosPhi(v, triI.n);
                    float cosPhiJ = dCosPhi(-v, triJ.n);
                    if (cosPhiI > ZERO && cosPhiJ > ZERO) {
                        contrib = (cosPhiI * cosPhiJ) / (PI * distSqr);
                    }
                }
            }
        }
    }

    uint32_t lane = threadIdx.x & 31u;
    uint32_t groupStart = lane & ~15u;
    float sum = ZERO;
    for (int k = 0; k < NUM_RAYS; ++k) {
        float val = __shfl_sync(0xffffffffu, contrib, groupStart + k);
        if ((lane & 15u) == 0u) sum += val;
    }
    if (active && (lane & 15u) == 0u) {
        kij[static_cast<size_t>(i) * N + j] = sum * INV_NUM_RAYS;
    }
}

__global__ void simulationKernel(const int* __restrict__ tau,
                                 const float* __restrict__ kij,
                                 const float* __restrict__ areas,
                                 const float* __restrict__ rho,
                                 float* __restrict__ radB,
                                 int N, int t, int timeOff, int source) {
    extern __shared__ float terms[];
    int i = blockIdx.x;

    const int* tauRow = tau + static_cast<size_t>(i) * N;
    const float* kijRow = kij + static_cast<size_t>(i) * N;

    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float val = ZERO;
        if (j != i) {
            int tauij = tauRow[j];
            if (t >= tauij) {
                float kijv = kijRow[j];
                if (kijv > ZERO) {
                    int srcTime = t - tauij;
                    float radJ = radB[static_cast<size_t>(srcTime) * N + j];
                    if (radJ > ZERO) {
                        float term = kijv * areas[j];
                        if (term > ONE) term = ONE;
                        val = term * radJ;
                    }
                }
            }
        }
        terms[j] = val;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float sumB = ZERO;
        for (int j = 0; j < N; ++j) {
            sumB += terms[j];
        }
        float em = (i == source && t < timeOff) ? ONE : ZERO;
        radB[static_cast<size_t>(t) * N + i] = rho[i] * sumB + em;
    }
}

__global__ void corrKernel(const float* __restrict__ radB,
                           float* __restrict__ corr,
                           int N, int T, int source) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y;
    if (t >= T || i >= N) return;

    float sum = ZERO;
    for (int tt = t; tt < T; ++tt) {
        float pB = radB[static_cast<size_t>(tt) * N + i];
        float pS = radB[static_cast<size_t>(tt - t) * N + source];
        sum += pS * pB;
    }
    corr[static_cast<size_t>(i) * T + t] = sum;
}

__global__ void distKernel(const float* __restrict__ corr,
                           float* __restrict__ distances,
                           int N, int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float maxCorr = ZERO;
    int bestT = 0;
    const float* row = corr + static_cast<size_t>(i) * T;
    for (int t = 0; t < T; ++t) {
        float s = row[t];
        if (s > maxCorr) {
            maxCorr = s;
            bestT = t;
        }
    }
    distances[i] = WAVE_SPEED * static_cast<float>(bestT);
}

static int flattenOctree(const Octree& node, std::vector<DNode>& outNodes, std::vector<uint32_t>& outIdx) {
    int my = static_cast<int>(outNodes.size());
    outNodes.emplace_back();
    DNode g{};
    g.cx = node.center.x;
    g.cy = node.center.y;
    g.cz = node.center.z;
    g.hx = node.halfExtent.x;
    g.hy = node.halfExtent.y;
    g.hz = node.halfExtent.z;
    g.triStart = 0;
    g.triCount = 0;
    for (int ci = 0; ci < 8; ++ci) g.child[ci] = -1;

    if (!node.triangleIndices.empty()) {
        g.triStart = static_cast<int>(outIdx.size());
        g.triCount = static_cast<int>(node.triangleIndices.size());
        for (size_t idx : node.triangleIndices) outIdx.push_back(static_cast<uint32_t>(idx));
        outNodes[my] = g;
    } else {
        outNodes[my] = g;
        for (int ci = 0; ci < 8; ++ci) {
            if (node.children[ci]) {
                int ch = flattenOctree(*node.children[ci], outNodes, outIdx);
                outNodes[my].child[ci] = ch;
            }
        }
    }
    return my;
}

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
    size_t numTriangles = 0;
    size_t numTimesteps = 0;

    std::vector<Triangle> triangles;
    std::vector<val_t> areas;
    std::vector<val_t> rho;
    std::vector<val_t> kij;
    std::vector<val_t> radB;
    std::vector<val_t> distances;

    Octree octree;

    size_t sourceIndex = 0;

    DTri* d_tris = nullptr;
    DNode* d_nodes = nullptr;
    uint32_t* d_nodeTriIdx = nullptr;
    val_t* d_areas = nullptr;
    val_t* d_rho = nullptr;
    val_t* d_kij = nullptr;
    int* d_tau = nullptr;
    val_t* d_radB = nullptr;
    val_t* d_dist = nullptr;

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

    printf("Generated icosphere mesh with %zu triangles\n", state.numTriangles);

    // Build octree for spatial acceleration
    printf("Building octree...\n");
    state.octree.build(state.triangles);

    size_t N = state.numTriangles;

    // Initialize areas and reflectivity (host values used by simulation kernels)
    state.areas.resize(N);
    for (size_t i = 0; i < N; ++i) {
        state.areas[i] = state.triangles[i].area();
    }
    state.rho.resize(N, reflectivity);
    state.distances.resize(N, ZERO);

    // Prepare device triangle data
    std::vector<DTri> hTris(N);
    for (size_t i = 0; i < N; ++i) {
        const Triangle& t = state.triangles[i];
        DTri d;
        d.a = DVec3(t.a.x, t.a.y, t.a.z);
        Vec3 e1 = t.b - t.a;
        Vec3 e2 = t.c - t.a;
        d.e1 = DVec3(e1.x, e1.y, e1.z);
        d.e2 = DVec3(e2.x, e2.y, e2.z);
        d.n = DVec3(t._normal.x, t._normal.y, t._normal.z);
        Vec3 c = t.center();
        d.center = DVec3(c.x, c.y, c.z);
        hTris[i] = d;
    }

    // Flatten octree into device-friendly node and index arrays
    std::vector<DNode> hNodes;
    std::vector<uint32_t> hNodeIdx;
    if (!state.triangles.empty()) {
        flattenOctree(state.octree, hNodes, hNodeIdx);
    }

    // Allocate and upload device state
    CUDA_CHECK(cudaMalloc((void**)&state.d_tris, hTris.size() * sizeof(DTri)));
    CUDA_CHECK(cudaMemcpy(state.d_tris, hTris.data(), hTris.size() * sizeof(DTri), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMalloc((void**)&state.d_nodes, hNodes.size() * sizeof(DNode)));
    CUDA_CHECK(cudaMemcpy(state.d_nodes, hNodes.data(), hNodes.size() * sizeof(DNode), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMalloc((void**)&state.d_nodeTriIdx, hNodeIdx.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(state.d_nodeTriIdx, hNodeIdx.data(), hNodeIdx.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMalloc((void**)&state.d_areas, N * sizeof(val_t)));
    CUDA_CHECK(cudaMemcpy(state.d_areas, state.areas.data(), N * sizeof(val_t), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMalloc((void**)&state.d_rho, N * sizeof(val_t)));
    CUDA_CHECK(cudaMemcpy(state.d_rho, state.rho.data(), N * sizeof(val_t), cudaMemcpyHostToDevice));

    size_t nn = N * N;
    size_t tn = timesteps * N;
    CUDA_CHECK(cudaMalloc((void**)&state.d_kij, nn * sizeof(val_t)));
    CUDA_CHECK(cudaMemset(state.d_kij, 0, nn * sizeof(val_t)));
    CUDA_CHECK(cudaMalloc((void**)&state.d_tau, nn * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&state.d_radB, tn * sizeof(val_t)));
    CUDA_CHECK(cudaMalloc((void**)&state.d_dist, N * sizeof(val_t)));

    size_t smemBytes = N * sizeof(val_t);
    if (smemBytes > 48 * 1024) {
        CUDA_CHECK(cudaFuncSetAttribute(simulationKernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(smemBytes)));
    }
}

void freeDeviceState(SimulationState& state) {
    if (state.d_tris) cudaFree(state.d_tris);
    if (state.d_nodes) cudaFree(state.d_nodes);
    if (state.d_nodeTriIdx) cudaFree(state.d_nodeTriIdx);
    if (state.d_areas) cudaFree(state.d_areas);
    if (state.d_rho) cudaFree(state.d_rho);
    if (state.d_kij) cudaFree(state.d_kij);
    if (state.d_tau) cudaFree(state.d_tau);
    if (state.d_radB) cudaFree(state.d_radB);
    if (state.d_dist) cudaFree(state.d_dist);
    state.d_tris = nullptr;
    state.d_nodes = nullptr;
    state.d_nodeTriIdx = nullptr;
    state.d_areas = nullptr;
    state.d_rho = nullptr;
    state.d_kij = nullptr;
    state.d_tau = nullptr;
    state.d_radB = nullptr;
    state.d_dist = nullptr;
}

// ============================================================================
// Precomputation Phase
// ============================================================================

void computeFormFactors(SimulationState& state, bool needHostKij) {
    printf("Computing form factors (Kij)...\n");
    HostMT19937 mt(42);

    const size_t N = state.numTriangles;
    if (N == 0) return;

    const size_t batchPairs = 8192;
    const size_t randBytes = batchPairs * 64 * sizeof(float);
    const size_t pairBytes = batchPairs * sizeof(uint32_t);
    const size_t slotBytes = randBytes + pairBytes;
    const size_t totalBytes = 2 * slotBytes;

    char* hBase = nullptr;
    char* dBase = nullptr;
    bool usePinned = (N >= 512);
    if (usePinned) {
        CUDA_CHECK(cudaHostAlloc((void**)&hBase, totalBytes, cudaHostAllocDefault));
    } else {
        hBase = static_cast<char*>(std::malloc(totalBytes));
        if (!hBase) {
            fprintf(stderr, "Host allocation failed\n");
            exit(1);
        }
    }
    CUDA_CHECK(cudaMalloc((void**)&dBase, totalBytes));

    float* hRand[2];
    uint32_t* hPairs[2];
    float* dRand[2];
    uint32_t* dPairs[2];
    cudaStream_t streams[2] = {nullptr, nullptr};
    cudaEvent_t doneEv[2] = {nullptr, nullptr};
    bool evPending[2] = {false, false};

    for (int s = 0; s < 2; ++s) {
        hRand[s] = reinterpret_cast<float*>(hBase + s * slotBytes);
        hPairs[s] = reinterpret_cast<uint32_t*>(hBase + s * slotBytes + randBytes);
        dRand[s] = reinterpret_cast<float*>(dBase + s * slotBytes);
        dPairs[s] = reinterpret_cast<uint32_t*>(dBase + s * slotBytes + randBytes);
        CUDA_CHECK(cudaStreamCreate(&streams[s]));
        CUDA_CHECK(cudaEventCreateWithFlags(&doneEv[s], cudaEventDisableTiming));
    }

    const size_t threads = 256;
    unsigned hc = std::thread::hardware_concurrency();
    if (hc == 0) hc = 4;
    int ngen = static_cast<int>(std::min<unsigned>(16u, hc));
    if (ngen < 1) ngen = 1;
    bool usePool = (N >= 512 && ngen > 1);
    std::unique_ptr<RngPool> pool;
    std::vector<uint32_t> startStates;
    std::vector<int> bStart, bEnd;
    if (usePool) {
        pool = std::make_unique<RngPool>(ngen);
        startStates.resize(static_cast<size_t>(ngen) * 624);
        bStart.resize(ngen);
        bEnd.resize(ngen);
    }

    size_t slot = 0;
    size_t pairCount = 0;

    auto flushBatch = [&]() {
        if (pairCount == 0) return;
        int s = static_cast<int>(slot);

        if (usePool) {
            if (mt.idx >= 624) {
                mtTwistBlock(mt.st);
                mt.idx = 0;
            }
            uint32_t idx0 = static_cast<uint32_t>(mt.idx);
            size_t Ltot = pairCount * 64;
            size_t blocksNeeded = (static_cast<size_t>(idx0) + Ltot + 623) / 624;
            for (int t = 0; t < ngen; ++t) {
                bStart[t] = static_cast<int>((static_cast<size_t>(t) * blocksNeeded) / ngen);
                bEnd[t] = static_cast<int>((static_cast<size_t>(t + 1) * blocksNeeded) / ngen);
            }

            uint32_t temp[624];
            std::memcpy(temp, mt.st, sizeof(temp));
            size_t cur = 0;
            for (int t = 0; t < ngen; ++t) {
                while (cur < static_cast<size_t>(bStart[t])) {
                    mtTwistBlock(temp);
                    ++cur;
                }
                std::memcpy(startStates.data() + static_cast<size_t>(t) * 624, temp, sizeof(temp));
            }
            while (cur < blocksNeeded - 1) {
                mtTwistBlock(temp);
                ++cur;
            }
            std::memcpy(mt.st, temp, sizeof(temp));
            size_t nextPos = static_cast<size_t>(idx0) + Ltot;
            mt.idx = static_cast<int>(nextPos - (blocksNeeded - 1) * 624);

            pool->run(idx0, Ltot, hRand[s], startStates.data(), bStart.data(), bEnd.data());
        } else {
            mt.fill(pairCount * 64, hRand[s]);
        }

        CUDA_CHECK(cudaMemcpyAsync(dPairs[s], hPairs[s], pairCount * sizeof(uint32_t),
                                   cudaMemcpyHostToDevice, streams[s]));
        CUDA_CHECK(cudaMemcpyAsync(dRand[s], hRand[s], pairCount * 64 * sizeof(float),
                                   cudaMemcpyHostToDevice, streams[s]));
        const size_t totalThreads = pairCount * NUM_RAYS;
        const size_t blocks = (totalThreads + threads - 1) / threads;
        kijKernel<<<static_cast<unsigned>(blocks), static_cast<unsigned>(threads), 0, streams[s]>>>(
            state.d_tris, state.d_nodes, state.d_nodeTriIdx,
            dPairs[s], dRand[s], state.d_kij,
            static_cast<uint32_t>(pairCount), static_cast<int>(N));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(doneEv[s], streams[s]));
        evPending[s] = true;

        slot ^= 1;
        if (evPending[slot]) {
            CUDA_CHECK(cudaEventSynchronize(doneEv[slot]));
            evPending[slot] = false;
        }
        pairCount = 0;
    };

    for (size_t i = 0; i < N; ++i) {
        const Vec3 ni = state.triangles[i].normal();
        for (size_t j = 0; j < N; ++j) {
            if (i == j) continue;
            if (ni.dot(state.triangles[j].normal()) > 0.99f) continue;
            int s = static_cast<int>(slot);
            hPairs[s][pairCount] = (static_cast<uint32_t>(i) << 16) | static_cast<uint32_t>(j);
            ++pairCount;
            if (pairCount == batchPairs) flushBatch();
        }
    }
    flushBatch();

    for (int s = 0; s < 2; ++s) {
        CUDA_CHECK(cudaStreamSynchronize(streams[s]));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    for (int s = 0; s < 2; ++s) {
        CUDA_CHECK(cudaEventDestroy(doneEv[s]));
        CUDA_CHECK(cudaStreamDestroy(streams[s]));
    }
    if (usePinned) {
        CUDA_CHECK(cudaFreeHost(hBase));
    } else {
        std::free(hBase);
    }
    CUDA_CHECK(cudaFree(dBase));

    for (size_t m = 100; m <= N; m += 100) {
        printf("  Progress: %zu/%zu triangles\n", m, N);
    }
    if (N % 100 != 0) {
        printf("  Progress: %zu/%zu triangles\n", N, N);
    }

    if (needHostKij) {
        size_t nn = N * N;
        state.kij.resize(nn);
        CUDA_CHECK(cudaMemcpy(state.kij.data(), state.d_kij, nn * sizeof(val_t), cudaMemcpyDeviceToHost));
    }
}

void computeTimeDelays(SimulationState& state) {
    printf("Computing time delays (Tau)...\n");

    int N = static_cast<int>(state.numTriangles);
    if (N > 0) {
        dim3 block(256);
        dim3 grid(static_cast<unsigned>((N + 255) / 256), static_cast<unsigned>(N));
        tauKernel<<<grid, block>>>(state.d_tris, state.d_tau, N);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }
}

// ============================================================================
// Simulation Phase (Wave Propagation)
// ============================================================================

void runSimulation(SimulationState& state, bool needHostRadB) {
    printf("Running wave propagation simulation...\n");

    int N = static_cast<int>(state.numTriangles);
    int T = static_cast<int>(state.numTimesteps);
    size_t tn = state.numTimesteps * state.numTriangles;
    if (tn > 0) {
        CUDA_CHECK(cudaMemset(state.d_radB, 0, tn * sizeof(val_t)));
    }

    int timeOff = T / 2;
    int source = static_cast<int>(state.sourceIndex);
    size_t smemBytes = state.numTriangles * sizeof(val_t);
    for (int t = 0; t < T; ++t) {
        if (N > 0) {
            simulationKernel<<<static_cast<unsigned>(N), 256, smemBytes>>>(
                state.d_tau, state.d_kij, state.d_areas,
                state.d_rho, state.d_radB,
                N, t, timeOff, source);
            CUDA_CHECK(cudaGetLastError());
        }
        if ((t + 1) % 10 == 0 || t + 1 == T) {
            printf("  Timestep %d/%d\n", t + 1, T);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    if (needHostRadB) {
        state.radB.resize(tn);
        if (tn > 0) {
            CUDA_CHECK(cudaMemcpy(state.radB.data(), state.d_radB, tn * sizeof(val_t), cudaMemcpyDeviceToHost));
        }
    }
}

// ============================================================================
// Distance Computation (Cross-Correlation)
// ============================================================================

void computeDistances(SimulationState& state) {
    printf("Computing distances via cross-correlation...\n");

    int N = static_cast<int>(state.numTriangles);
    int T = static_cast<int>(state.numTimesteps);
    size_t NT = state.numTriangles * state.numTimesteps;
    float* d_corr = nullptr;
    if (NT > 0) {
        CUDA_CHECK(cudaMalloc((void**)&d_corr, NT * sizeof(val_t)));
    }

    if (NT > 0 && N > 0) {
        dim3 gridCorr(static_cast<unsigned>((T + 255) / 256), static_cast<unsigned>(N));
        corrKernel<<<gridCorr, 256>>>(state.d_radB, d_corr, N, T, static_cast<int>(state.sourceIndex));
        CUDA_CHECK(cudaGetLastError());
        unsigned blocks = static_cast<unsigned>((N + 255) / 256);
        distKernel<<<blocks, 256>>>(d_corr, state.d_dist, N, T);
        CUDA_CHECK(cudaGetLastError());
    } else if (N > 0) {
        CUDA_CHECK(cudaMemset(state.d_dist, 0, static_cast<size_t>(N) * sizeof(val_t)));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    if (N > 0) {
        CUDA_CHECK(cudaMemcpy(state.distances.data(), state.d_dist,
                               static_cast<size_t>(N) * sizeof(val_t), cudaMemcpyDeviceToHost));
    }
    if (d_corr) CUDA_CHECK(cudaFree(d_corr));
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
    computeFormFactors(state, validate);

    auto endPre = std::chrono::high_resolution_clock::now();
    auto preDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endPre - startPre).count();

    printf("Precomputation time: %ld ms\n", preDuration);
    printf("\n");

    // Simulation
    auto startSim = std::chrono::high_resolution_clock::now();

    runSimulation(state, validate);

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
            freeDeviceState(state);
            return 1;
        }
    }

    freeDeviceState(state);
    return 0;
}
