/**
 * Room Response Simulation Benchmark (Hybrid MPI + OpenMP + CUDA)
 *
 * This implementation parallelizes room impulse response simulation using
 * radiosity-based wave propagation. It models how sound/light waves propagate
 * between surfaces in a room by computing:
 *
 * 1. Form factors (Kij) between all pairs of triangles based on visibility and geometry
 * 2. Wave propagation using radiosity equations with time delays (Tau)
 * 3. Distance estimation via cross-correlation of radiosity values
 *
 * Parallelization:
 *   - MPI distributes triangle rows across processes (and across nodes/GPUs)
 *   - CUDA accelerates form-factor visibility, wave propagation, and distances
 *   - OpenMP parallelizes host setup, RNG production and distributed validation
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
#include <cuda_runtime.h>
#include <omp.h>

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

// Global parallelization state
static int g_rank = 0;
static int g_size = 1;
static bool g_validate = false;
static int g_numFfThreads = 1;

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
// Random Number Generation (bit-exact std::mt19937(42) stream, parallelizable)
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

// Exact MT19937 implementation matching libstdc++ std::mt19937(42)
// plus jump-ahead capability so the exact global random stream can be split
// across MPI ranks and OpenMP threads without changing sampled values.

static inline void mtTwist(uint32_t* mt) {
    constexpr int N = 624, M = 397;
    constexpr uint32_t mag01[2] = {0U, 0x9908b0dfU};
    for (int i = 0; i < N - M; ++i) {
        uint32_t y = (mt[i] & 0x80000000U) | (mt[i + 1] & 0x7fffffffU);
        mt[i] = mt[i + M] ^ (y >> 1) ^ mag01[y & 1];
    }
    for (int i = N - M; i < N - 1; ++i) {
        uint32_t y = (mt[i] & 0x80000000U) | (mt[i + 1] & 0x7fffffffU);
        mt[i] = mt[i + (M - N)] ^ (y >> 1) ^ mag01[y & 1];
    }
    uint32_t y = (mt[N - 1] & 0x80000000U) | (mt[0] & 0x7fffffffU);
    mt[N - 1] = mt[M - 1] ^ (y >> 1) ^ mag01[y & 1];
}

static inline uint32_t mtTemper(uint32_t y) {
    y ^= (y >> 11);
    y ^= (y << 7) & 0x9d2c5680U;
    y ^= (y << 15) & 0xefc60000U;
    y ^= (y >> 18);
    return y;
}

// Characteristic polynomial of MT19937 block transition (degree 19937,
// coefficient bit i is for x^i).  Computed offline by Berlekamp-Massey.
static constexpr int MTP_L = 19937;
static constexpr int MTP_NW = (MTP_L + 64) / 64;
static const uint64_t MTP_WORDS[MTP_NW] = {
    0x0000000000000001ULL, 0x0000000000000000ULL, 0x0000001000000000ULL, 0x0000000000000080ULL,
    0x0810000041120002ULL, 0x0100082208020100ULL, 0x9820082480240824ULL, 0x1800802048208104ULL,
    0x8260806001609224ULL, 0x20088241a1292061ULL, 0xb6c9024126209329ULL, 0x264f9610949e3004ULL,
    0x4899f2c1a08da05aULL, 0x19913f81f1b89f5bULL, 0x6f8d6f40a8243b62ULL, 0x62dd3fe3bee2fb74ULL,
    0x8249fde26be21bfdULL, 0xb6aeb37066d6d220ULL, 0xc31ecc60bfaad39bULL, 0xc1bf8e89f3691dceULL,
    0x48f12accc2d6b602ULL, 0xf5c1e2155b535864ULL, 0xdc08951bebc3650dULL, 0x5719a81f571c6f28ULL,
    0x008868a4bdbc79dbULL, 0x4c29dd776171dbcbULL, 0xfb7721e0463b5c4cULL, 0xc7baa544112e9416ULL,
    0xb84833c43c3da134ULL, 0x8a60a405935bad1cULL, 0x884eb82616398d04ULL, 0xa23c27c5d194b40cULL,
    0xb15a87d3cd72a4eaULL, 0x06fec3e79e2ef5c3ULL, 0x9fa9147c8432074aULL, 0xc2c5379d73e56ff3ULL,
    0x1db3b05e3f067ecfULL, 0x19dc3ad5cef9b909ULL, 0xf475f26cf2797312ULL, 0x2c21cdf677e9baa4ULL,
    0xae20eb6c61345979ULL, 0xb5a7d19086d12832ULL, 0x7e1dc8c0c6581c54ULL, 0x88d059d3f21a415bULL,
    0x3cb88d45c07de0b4ULL, 0x162cb268d5a0eb8fULL, 0x002760d9fe6909a1ULL, 0x0daedd08b0ad4cc1ULL,
    0x400c528c1a39a7daULL, 0x237de99cf8924f24ULL, 0x927c24c0934eed75ULL, 0x307bf640a2f47d87ULL,
    0x4ce647105be8c40cULL, 0x440adde4a9659370ULL, 0x468c61f30cf50b3aULL, 0x22291b395812cea7ULL,
    0x82ebc4f28de92839ULL, 0xebf06bdead4336cdULL, 0x8783a5cd27b1eacbULL, 0xaae3b361fed9fe12ULL,
    0xaa876686596b9efeULL, 0x96a95a74f33e02dcULL, 0x50bcb9bcb370ceb0ULL, 0x8b85a62af239df68ULL,
    0xf706237ad6cd737aULL, 0xc55a10f0ca002968ULL, 0x32dc38aa06dd9dd7ULL, 0x82f70408721d69f7ULL,
    0xe5331e31c13602ecULL, 0x037bfe8ae90cf354ULL, 0xc18876d1538ebbc4ULL, 0xc9d6d64200546e03ULL,
    0x08dc65e2677ad3b9ULL, 0x6a74abc30de2ce14ULL, 0x90cc940f52708ae4ULL, 0xa2ca3cdcf5d07360ULL,
    0x1d30e41404267dc7ULL, 0x715934298763f8f3ULL, 0x45c4d1e6e97a5f3dULL, 0x4cae3cc29a9b2e9aULL,
    0xb15038bd6b417939ULL, 0xc8025eeb7437272cULL, 0x36034a5d66f4d000ULL, 0x0ea91f8f46d37751ULL,
    0x8ed158d32b38e95bULL, 0xa1ad48dd052cedeaULL, 0x5a8071cae0c9bb02ULL, 0x8aa3910bbf0d5897ULL,
    0x407f490fdbcd1b56ULL, 0xfab175edc034c823ULL, 0x68d3b8b38ab56c6eULL, 0x7da00cbba4638bddULL,
    0xade19def41a01761ULL, 0x65b4cfb8dec88732ULL, 0x083e99a04f77b44cULL, 0x83d6de4cec0f7a58ULL,
    0xaa5fb434a96200cdULL, 0xc76c68841f218917ULL, 0xb2a16c636771a789ULL, 0x63ffbe46501219c8ULL,
    0xf164e4cbe75920d2ULL, 0x693b3363fdbdc995ULL, 0x2e1d8fb3eaea9e41ULL, 0x421cc0782b2f5b6fULL,
    0xa4785f3a516e94b4ULL, 0xbf769d9e8c4d1e19ULL, 0x824f9920c6d24f6dULL, 0x95336c21e358c7f8ULL,
    0xc7f9d1b960dd189eULL, 0xae464a3e3ab3e28fULL, 0xc218d072666d4132ULL, 0x225c1a3fd17dadb8ULL,
    0x5909c08a1e99590fULL, 0x3b699a177a10dc04ULL, 0x920cbbe90da71af7ULL, 0x5b15f989c6142e05ULL,
    0x1770bc0e59dedf0aULL, 0xc8cd99b3799137e1ULL, 0xad5804427648fe45ULL, 0xdbb48bee2401b690ULL,
    0x168eb5156e3579c2ULL, 0x3246d418892f9224ULL, 0x29bc1d67273d1844ULL, 0xbe0a4957ae567225ULL,
    0xfd50aaa28ad1e66eULL, 0xdcf0dfaad39c0516ULL, 0xe9cdf9bcd068e404ULL, 0xd0fe190ebb2f0bb2ULL,
    0x8b737dc5e26c6ee2ULL, 0x67113d1cc788b0f7ULL, 0xa640447a05608fb4ULL, 0x4fd8c286a8be3935ULL,
    0x0f805b64cff8dfc7ULL, 0xb46cfa16d68ade1dULL, 0x48527b15f83ef216ULL, 0x3b41985838877cafULL,
    0x02d6ad24ec951572ULL, 0xd9dbe47409f0969dULL, 0x2bf01f66a2e4286bULL, 0x3b60d5705120d58cULL,
    0x1b83e503df9b5b67ULL, 0xf706b2010c553f01ULL, 0x65f6e5694bcbdb61ULL, 0x24bb56508b5672e1ULL,
    0xfe59d67b9b25b2c4ULL, 0xa817af8a02505245ULL, 0xb17436edbcfe4374ULL, 0xecc37570c190cf0fULL,
    0xa843178d2403654eULL, 0x3fc744229a444bb8ULL, 0xd51304f735252c6fULL, 0x3e8d050bf8c36cffULL,
    0x7ef62359ac3c0bdfULL, 0x8f659843d97c5673ULL, 0xc43bd0809a992dfbULL, 0x2817dd5f470f8deeULL,
    0x8f04404e14c1f62dULL, 0xa368b283c5b8dcdaULL, 0x5448d25590aae276ULL, 0x9eda069a279952c7ULL,
    0x04ff8fa70b5129b7ULL, 0x55f9f7d3932544fcULL, 0x4ae2b7029b94fb68ULL, 0x8b7c6885b0075c2bULL,
    0x66cb11cda067badfULL, 0x057005e4e5c2a8adULL, 0x5cea5c6f1fe94020ULL, 0x20886dc35d17ad2eULL,
    0x57f0c9e541971cfdULL, 0xcec64ead02656a52ULL, 0x5e10ca54c9a8ce77ULL, 0xcbc66b14c9e028f5ULL,
    0xccf6e2f0301225bfULL, 0xaf294c848cab7a1dULL, 0x3ebb874254ffca76ULL, 0x06e4720ab95f3c19ULL,
    0x64c272f57bf90787ULL, 0x27ee23225a6a31ebULL, 0x79bc36fa1a5e2ebeULL, 0x8dbbc29cb41360c7ULL,
    0x42ab2c9cc2cfc593ULL, 0x6697be7425b8d181ULL, 0x5000fcf74b199985ULL, 0x4a1c84ba5e70248fULL,
    0xc3d74cc02c022370ULL, 0x67c72185d492a409ULL, 0x1c7e3e7e5a64f036ULL, 0x000f34b2824c65d7ULL,
    0x121afc76e9879744ULL, 0xdfc63e7f96daf4eeULL, 0x2d090b2688a4c5c6ULL, 0xc260326dd6548732ULL,
    0x5bec3a029f46341aULL, 0xe2f76131ee650817ULL, 0xd0106bba816faf47ULL, 0xaf11d540d1203f29ULL,
    0x5c9b65a07ba3ba0fULL, 0x4ab0b3fd8e61bbbaULL, 0x4a1e756980aba20bULL, 0x1fff031448266319ULL,
    0xa58f9302a0121c45ULL, 0x1c3be228a207a52fULL, 0x0c94d929e914b90aULL, 0x31c8a17c057a154aULL,
    0x24f514e80a505d76ULL, 0x79eb43646669a4d9ULL, 0xa0d64675f2198457ULL, 0x9abc9c1280931864ULL,
    0x5e19f52a4afc9c3bULL, 0xe02ce771756cc05cULL, 0x7acb009fedaf34f8ULL, 0x8cb6548a65885141ULL,
    0x34915daa9efe7335ULL, 0x0d21d23cc49423adULL, 0x5f5de75a511afa18ULL, 0x5fd5133369dad55eULL,
    0x2108d9dff0f3dfa8ULL, 0x47136bca5fedbe54ULL, 0x34a8fc5a478559c2ULL, 0x04e2f84ae7fd52cdULL,
    0x3d3ae4d9c98582abULL, 0x5b54c361d420e029ULL, 0x00aa6a33e7c7cac2ULL, 0xf803aebd69e8ef23ULL,
    0xbd030cc76ee23eedULL, 0x299808881012bb3aULL, 0xd7550d5ca7468686ULL, 0x351734be12a61880ULL,
    0xcb6f42458555dae9ULL, 0x9a75a23121ac566bULL, 0x147df9f0021301ddULL, 0x1bc90db971e10530ULL,
    0x87be2990ec2ecca9ULL, 0xee3dc504823611efULL, 0x318b8a93ad2e5f90ULL, 0x61ff9e160d7d9ac7ULL,
    0x94f8fa767aa104d3ULL, 0x97042f4ab554ff82ULL, 0x493ad0f0530479d8ULL, 0x4021d3d2fc069846ULL,
    0xef8232c6967324d9ULL, 0x73eaa3ceb057ed4aULL, 0xe55a469da537d29eULL, 0xc95f20810a0064bdULL,
    0x206c5b098d9d65ddULL, 0x325a34ef9327c150ULL, 0xc19d62f0325d2323ULL, 0xa46fcbe1ee8587e1ULL,
    0x79fd8dff36f96a55ULL, 0x38a117878e4976e2ULL, 0x53b83a0b67c8067fULL, 0xf45ded257f82cdddULL,
    0xc43b4974a6e59801ULL, 0xec17f6d433c99bb5ULL, 0x26d40446396826d6ULL, 0xc9c88484c71411aaULL,
    0x11f5a4b8d5e53800ULL, 0xb96e167fff4c4141ULL, 0x362c4185d82037c0ULL, 0x9515705b195e0a33ULL,
    0xc22bcc84ded35512ULL, 0xefe4df3b5e1648dcULL, 0xdee1c68b4a909a91ULL, 0x1a60124af5ea9aefULL,
    0xc8f79103b518bfb5ULL, 0x7e6fe391e3cb3698ULL, 0x8649cf288e9bcbe6ULL, 0xbac2693acf0e84abULL,
    0x131e8baf46948c33ULL, 0xef72fe3f9ab8da73ULL, 0xfdf4d5ab37dae9b0ULL, 0x1d51364b95232db3ULL,
    0xf4c54b68902c32f8ULL, 0x01d0640ef5e3312aULL, 0x4dcaedfcc7580d5aULL, 0x4c266a1096b779eaULL,
    0x855fedc7a62a4e16ULL, 0xf084a31697c228a8ULL, 0x830c0784a26ddfd9ULL, 0x6c70e23baf117b7eULL,
    0x7727ef305961953eULL, 0x977b6ac815504712ULL, 0x2b129fa8db66341bULL, 0xc2846be12c067c70ULL,
    0x1ee13402485bc22cULL, 0xfa0f5032b260019cULL, 0x500c828b069cace5ULL, 0x421d97f4a8e11809ULL,
    0x80380c015a01d059ULL, 0x2aa176093056c25bULL, 0x66094857c09a0484ULL, 0x6016c098054026e1ULL,
    0xc09c042400e10101ULL, 0x01d02aa04f008001ULL, 0x01a050025810c018ULL, 0x4a003014c0360030ULL,
    0x6801c00601000ae0ULL, 0xc00e007001004c00ULL, 0x0100038002001005ULL, 0x008005001004802cULL,
    0x10009001c0000030ULL, 0x1804000c00400200ULL, 0x000a005002001000ULL, 0x0010000010003800ULL,
    0x0080000000014002ULL, 0x0000000100000000ULL, 0x0000400200100080ULL, 0x0002001000800400ULL,
    0x0010008004000000ULL, 0x0000000000000002ULL, 0x0000000000020000ULL, 0x0000000200000000ULL,
};

struct MtPoly {
    uint64_t w[MTP_NW];
    MtPoly() { std::memset(w, 0, sizeof(w)); }
};

static inline void mtXorShift(uint64_t* dst, const uint64_t* src, int nsrc, int shift) {
    int ws = shift >> 6, bs = shift & 63;
    if (bs == 0) {
        for (int i = 0; i < nsrc; ++i) dst[ws + i] ^= src[i];
    } else {
        uint64_t carry = 0;
        for (int i = 0; i < nsrc; ++i) {
            uint64_t v = src[i];
            dst[ws + i] ^= (v << bs) | carry;
            carry = v >> (64 - bs);
        }
        if (carry) dst[ws + nsrc] ^= carry;
    }
}

static void mtReducePoly(uint64_t* a, int nwords) {
    int top = nwords - 1;
    while (top >= 0 && a[top] == 0) --top;
    while (top >= 0 && top * 64 + 63 >= MTP_L) {
        int bit = top * 64 + (63 - __builtin_clzll(a[top]));
        if (bit < MTP_L) break;
        mtXorShift(a, MTP_WORDS, MTP_NW, bit - MTP_L);
        while (top >= 0 && a[top] == 0) --top;
    }
}

static void mtPolyMul(const MtPoly& a, const MtPoly& b, MtPoly& out) {
    constexpr int TMPW = 2 * MTP_NW + 2;
    uint64_t tmp[TMPW];
    std::memset(tmp, 0, sizeof(tmp));
    for (int i = 0; i < MTP_NW; ++i) {
        uint64_t x = a.w[i];
        while (x) {
            int bit = __builtin_ctzll(x);
            mtXorShift(tmp, b.w, MTP_NW, i * 64 + bit);
            x &= x - 1;
        }
    }
    mtReducePoly(tmp, TMPW);
    std::memcpy(out.w, tmp, MTP_NW * sizeof(uint64_t));
}

static void mtPolySquare(const MtPoly& a, MtPoly& out) {
    constexpr int TMPW = 2 * MTP_NW + 2;
    uint64_t tmp[TMPW];
    std::memset(tmp, 0, sizeof(tmp));
    for (int i = 0; i < MTP_NW; ++i) {
        uint64_t x = a.w[i];
        while (x) {
            int bit = __builtin_ctzll(x);
            int pos = (i * 64 + bit) * 2;
            tmp[pos >> 6] |= 1ULL << (pos & 63);
            x &= x - 1;
        }
    }
    mtReducePoly(tmp, TMPW);
    std::memcpy(out.w, tmp, MTP_NW * sizeof(uint64_t));
}

struct JumpTables {
    static constexpr uint64_t USE_THRESHOLD = 20000; // blocks of 624 outputs
    int bits = 0;
    std::vector<MtPoly> pow2;

    void build(int maxBits) {
        bits = maxBits;
        pow2.resize(maxBits);
        if (maxBits <= 0) return;
        pow2[0].w[0] = 1ULL << 1; // x
        for (int k = 1; k < maxBits; ++k) {
            mtPolySquare(pow2[k - 1], pow2[k]);
        }
    }

    void polyPowX(uint64_t n, MtPoly& res) const {
        std::memset(res.w, 0, sizeof(res.w));
        res.w[0] = 1ULL;
        int k = 0;
        MtPoly tmp;
        while (n) {
            if (n & 1ULL) {
                mtPolyMul(res, pow2[k], tmp);
                res = tmp;
            }
            n >>= 1;
            ++k;
        }
    }
};

class ExactMT {
public:
    uint32_t st[624];
    int idx;

    explicit ExactMT(uint32_t seed = 42) { init(seed); }

    void init(uint32_t seed) {
        st[0] = seed;
        for (int i = 1; i < 624; ++i) {
            st[i] = 1812433253U * (st[i - 1] ^ (st[i - 1] >> 30)) + static_cast<uint32_t>(i);
        }
        idx = 624;
    }

    inline uint32_t nextRaw() {
        if (idx >= 624) {
            mtTwist(st);
            idx = 0;
        }
        return st[idx++];
    }

    inline uint32_t next() { return mtTemper(nextRaw()); }

    // Matches std::uniform_real_distribution<float>(0,1) with std::mt19937
    inline float gen() {
        return static_cast<float>(next()) / 4294967296.0f;
    }

    // Advance by n generated numbers (exact stream position) and leave the
    // generator ready to produce output number n next.
    void advance(uint64_t n, const JumpTables* jt) {
        mtTwist(st); // W_0: state array for output block 0
        uint64_t B = n / 624ULL;
        int r = static_cast<int>(n % 624ULL);
        if (B > 0) {
            bool useJump = false;
            if (jt && jt->bits > 0 && B > JumpTables::USE_THRESHOLD) {
                int need = 64 - __builtin_clzll(B);
                if (need <= jt->bits) useJump = true;
            }
            if (useJump) {
                MtPoly g;
                jt->polyPowX(B, g);
                uint32_t acc[624];
                std::memset(acc, 0, sizeof(acc));
                uint32_t cur[624];
                std::memcpy(cur, st, sizeof(cur));
                for (int i = 0; i < MTP_L; ++i) {
                    if ((g.w[i >> 6] >> (i & 63)) & 1ULL) {
                        for (int j = 0; j < 624; ++j) acc[j] ^= cur[j];
                    }
                    mtTwist(cur);
                }
                std::memcpy(st, acc, sizeof(acc));
            } else {
                for (uint64_t b = 0; b < B; ++b) mtTwist(st);
            }
        }
        idx = r;
    }
};

// ============================================================================
// Ray-Triangle Intersection (host reference) and Visibility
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
            return true;
        }
        return false;
    });
}

val_t cosPhi(const Vec3& v, const Vec3& normal) {
    val_t vNorm = v.norm();
    if (vNorm <= EPSILON) return ZERO;
    return std::max(ZERO, v.dot(normal) / vNorm);
}

// ============================================================================
// CUDA Device Geometry and Octree
// ============================================================================

struct DVec {
    float x, y, z;
};

struct GpuTri {
    DVec a, b, c, n;
};

struct GpuNode {
    float cx, cy, cz;
    float hx, hy, hz;
    int child[8];
    int triOffset;
    int triCount;
};

__device__ __forceinline__ DVec dadd(DVec a, DVec b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__device__ __forceinline__ DVec dsub(DVec a, DVec b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ __forceinline__ DVec dmul(DVec a, float s) { return {a.x * s, a.y * s, a.z * s}; }
__device__ __forceinline__ DVec ddiv(DVec a, float s) { return {a.x / s, a.y / s, a.z / s}; }
__device__ __forceinline__ DVec dneg(DVec a) { return {-a.x, -a.y, -a.z}; }

__device__ __forceinline__ float ddot(DVec a, DVec b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__device__ __forceinline__ DVec dcross(DVec a, DVec b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
__device__ __forceinline__ float dsqnorm(DVec a) { return a.x * a.x + a.y * a.y + a.z * a.z; }
__device__ __forceinline__ float dnorm(DVec a) { return sqrtf(dsqnorm(a)); }

__device__ __forceinline__ float dcosPhi(DVec v, DVec normal) {
    float vNorm = dnorm(v);
    if (vNorm <= EPSILON) return 0.0f;
    float tmp = ddot(v, normal) / vNorm;
    return (0.0f < tmp) ? tmp : 0.0f;
}

__device__ __forceinline__ bool rayIntersectsBoxDev(const GpuNode& node, DVec p1, DVec p2) {
    DVec d = dmul(dsub(p2, p1), 0.5f);
    DVec center = {node.cx, node.cy, node.cz};
    DVec c = dsub(dadd(p1, d), center);
    DVec ad = {fabsf(d.x), fabsf(d.y), fabsf(d.z)};

    if (fabsf(c.x) > node.hx + ad.x) return false;
    if (fabsf(c.y) > node.hy + ad.y) return false;
    if (fabsf(c.z) > node.hz + ad.z) return false;

    if (fabsf(d.y * c.z - d.z * c.y) > node.hy * ad.z + node.hz * ad.y + EPSILON) return false;
    if (fabsf(d.z * c.x - d.x * c.z) > node.hz * ad.x + node.hx * ad.z + EPSILON) return false;
    if (fabsf(d.x * c.y - d.y * c.x) > node.hx * ad.y + node.hy * ad.x + EPSILON) return false;
    return true;
}

__device__ __forceinline__ float rayTriangleIntersectDev(DVec orig, DVec dir, const GpuTri& tri) {
    DVec e1 = dsub(tri.b, tri.a);
    DVec e2 = dsub(tri.c, tri.a);
    DVec pvec = dcross(dir, e2);
    float det = ddot(e1, pvec);

    if (fabsf(det) < EPSILON) return FLT_MAX;

    float invDet = 1.0f / det;
    DVec tvec = dsub(orig, tri.a);
    float u = ddot(tvec, pvec) * invDet;
    if (u < 0.0f || u > 1.0f) return FLT_MAX;

    DVec qvec = dcross(tvec, e1);
    float v = ddot(dir, qvec) * invDet;
    if (v < 0.0f || u + v > 1.0f) return FLT_MAX;

    return ddot(e2, qvec) * invDet;
}

__device__ bool applyNodeDev(int nodeIdx, DVec p1, DVec p2, DVec dirNorm, float rayLen,
                             const GpuTri* __restrict__ tris,
                             const GpuNode* __restrict__ nodes,
                             const int* __restrict__ triIdx,
                             int srcIdx, int dstIdx) {
    int stack[64];
    int sp = 0;
    stack[sp++] = nodeIdx;
    while (sp > 0) {
        int ni = stack[--sp];
        const GpuNode node = nodes[ni];
        if (node.triCount > 0) {
            int off = node.triOffset;
            int cnt = node.triCount;
            for (int k = 0; k < cnt; ++k) {
                int idx = triIdx[off + k];
                if (idx == srcIdx || idx == dstIdx) continue;
                float dist = rayTriangleIntersectDev(p1, dirNorm, tris[idx]);
                if (dist > EPSILON && dist < rayLen - EPSILON) return true;
            }
            continue;
        }
        for (int c = 7; c >= 0; --c) {
            int ch = node.child[c];
            if (ch >= 0 && rayIntersectsBoxDev(nodes[ch], p1, p2)) {
                if (sp < 64) stack[sp++] = ch;
            }
        }
    }
    return false;
}

__device__ __forceinline__ bool isRayBlockedDev(DVec from, DVec to,
                                                const GpuTri* __restrict__ tris,
                                                const GpuNode* __restrict__ nodes,
                                                const int* __restrict__ triIdx,
                                                int root, int srcIdx, int dstIdx) {
    DVec dir = dsub(to, from);
    float rayLen = dnorm(dir);
    if (rayLen < EPSILON) return true;
    DVec dirNorm = ddiv(dir, rayLen);
    return applyNodeDev(root, from, to, dirNorm, rayLen, tris, nodes, triIdx, srcIdx, dstIdx);
}

// ============================================================================
// CUDA Kernels
// ============================================================================

__global__ void computeKijKernel(const GpuTri* __restrict__ tris,
                                 int N,
                                 const GpuNode* __restrict__ nodes,
                                 const int* __restrict__ triIdx,
                                 int root,
                                 const uint32_t* __restrict__ pairI,
                                 const uint32_t* __restrict__ pairJ,
                                 const float* __restrict__ rnd,
                                 int numPairs,
                                 int rowStartBase,
                                 float* __restrict__ kijRow) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= numPairs) return;

    int i = static_cast<int>(pairI[p]);
    int j = static_cast<int>(pairJ[p]);
    const GpuTri& ti = tris[i];
    const GpuTri& tj = tris[j];

    float kij = 0.0f;
    const int stride = numPairs;
    for (int r = 0; r < NUM_RAYS; ++r) {
        int base = 4 * r;
        float uI = rnd[(size_t)(base + 0) * stride + p];
        float vI = rnd[(size_t)(base + 1) * stride + p];
        float uJ = rnd[(size_t)(base + 2) * stride + p];
        float vJ = rnd[(size_t)(base + 3) * stride + p];

        if (uI + vI > 1.0f) {
            uI = 1.0f - uI;
            vI = 1.0f - vI;
        }
        if (uJ + vJ > 1.0f) {
            uJ = 1.0f - uJ;
            vJ = 1.0f - vJ;
        }

        DVec abI = dsub(ti.b, ti.a);
        DVec acI = dsub(ti.c, ti.a);
        DVec pI = dadd(dadd(ti.a, dmul(abI, uI)), dmul(acI, vI));

        DVec abJ = dsub(tj.b, tj.a);
        DVec acJ = dsub(tj.c, tj.a);
        DVec pJ = dadd(dadd(tj.a, dmul(abJ, uJ)), dmul(acJ, vJ));

        if (isRayBlockedDev(pI, pJ, tris, nodes, triIdx, root, i, j)) continue;

        DVec v = dsub(pJ, pI);
        float distSqr = dsqnorm(v);
        if (distSqr < EPSILON) continue;

        float cosPhiI = dcosPhi(v, ti.n);
        float cosPhiJ = dcosPhi(dneg(v), tj.n);
        if (cosPhiI <= 0.0f || cosPhiJ <= 0.0f) continue;

        kij += (cosPhiI * cosPhiJ) / (PI * distSqr);
    }

    size_t localI = static_cast<size_t>(i - rowStartBase);
    kijRow[localI * (size_t)N + (size_t)j] = kij * INV_NUM_RAYS;
}

__global__ void computeTauKernel(const float* __restrict__ centers, int N,
                                 int rowStart, int rows,
                                 int* __restrict__ tauRow) {
    size_t total = (size_t)rows * (size_t)N;
    for (size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         p < total;
         p += (size_t)gridDim.x * blockDim.x) {
        int localI = static_cast<int>(p / (size_t)N);
        int j = static_cast<int>(p % (size_t)N);
        int i = rowStart + localI;
        int val = 0;
        if (i != j) {
            float dx = centers[(size_t)i * 3 + 0] - centers[(size_t)j * 3 + 0];
            float dy = centers[(size_t)i * 3 + 1] - centers[(size_t)j * 3 + 1];
            float dz = centers[(size_t)i * 3 + 2] - centers[(size_t)j * 3 + 2];
            float dist = sqrtf(dx * dx + dy * dy + dz * dz);
            val = static_cast<int>(ceilf(dist * INV_WAVE_SPEED));
        }
        tauRow[p] = val;
    }
}

__global__ void transposeFloatKernel(const float* __restrict__ src,
                                     float* __restrict__ dst,
                                     int rows, int cols) {
    __shared__ float tile[32][33];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int col = blockIdx.x * 32 + tx;
    int row = blockIdx.y * 32 + ty;

    if (row < rows && col < cols) {
        tile[ty][tx] = src[(size_t)row * (size_t)cols + (size_t)col];
    }
    __syncthreads();

    int outRow = blockIdx.x * 32 + ty;
    int outCol = blockIdx.y * 32 + tx;
    if (outRow < cols && outCol < rows) {
        dst[(size_t)outRow * (size_t)rows + (size_t)outCol] = tile[tx][ty];
    }
}

__global__ void simulateStepKernel(int t,
                                   int rowStart, int rows,
                                   int N, int T,
                                   const float* __restrict__ kijRow,
                                   const int* __restrict__ tauRow,
                                   const float* __restrict__ areas,
                                   float* __restrict__ radB,
                                   int sourceIndex,
                                   int timeOff,
                                   float rhoVal) {
    __shared__ float sProd[256];
    __shared__ float sRad[256];
    int localI = blockIdx.x;
    if (localI >= rows) return;
    int i = rowStart + localI;

    const float* kijBase = kijRow + (size_t)localI * (size_t)N;
    const int* tauBase = tauRow + (size_t)localI * (size_t)N;
    float sumB = 0.0f;

    for (int jbase = 0; jbase < N; jbase += blockDim.x) {
        int j = jbase + threadIdx.x;
        float prod = 0.0f;
        float radJ = 0.0f;
        if (j < N && j != i) {
            int tauij = tauBase[j];
            if (t >= tauij) {
                float kij = kijBase[j];
                if (kij > 0.0f) {
                    size_t srcTime = (size_t)(t - tauij);
                    float rj = radB[srcTime * (size_t)N + (size_t)j];
                    if (rj > 0.0f) {
                        prod = kij * areas[j];
                        if (prod > 1.0f) prod = 1.0f;
                        radJ = rj;
                    }
                }
            }
        }
        if (j < N) {
            sProd[threadIdx.x] = prod;
            sRad[threadIdx.x] = radJ;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int cnt = min(static_cast<int>(blockDim.x), N - jbase);
            for (int k = 0; k < cnt; ++k) sumB += sProd[k] * sRad[k];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float emit = (i == sourceIndex && t < timeOff) ? 1.0f : 0.0f;
        radB[(size_t)t * (size_t)N + (size_t)i] = rhoVal * sumB + emit;
    }
}

__global__ void computeDistancesKernel(const float* __restrict__ radBByTri,
                                       int T, int rowStart, int rows,
                                       int sourceIndex,
                                       float* __restrict__ distancesLocal) {
    int localI = blockIdx.x;
    if (localI >= rows) return;
    int i = rowStart + localI;
    extern __shared__ float corr[];

    const float* pBrow = radBByTri + (size_t)i * (size_t)T;
    const float* pSrow = radBByTri + (size_t)sourceIndex * (size_t)T;

    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        float sum = 0.0f;
        for (int tt = t; tt < T; ++tt) {
            float pB = pBrow[tt];
            float pS = pSrow[tt - t];
            sum += pS * pB;
        }
        corr[t] = sum;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float maxCorr = 0.0f;
        int bestT = 0;
        for (int t = 0; t < T; ++t) {
            float sum = corr[t];
            if (sum > maxCorr) {
                maxCorr = sum;
                bestT = t;
            }
        }
        distancesLocal[localI] = WAVE_SPEED * static_cast<float>(bestT);
    }
}

__global__ void computeDistancesKernelSlow(const float* __restrict__ radBByTri,
                                           int T, int rowStart, int rows,
                                           int sourceIndex,
                                           float* __restrict__ distancesLocal) {
    int localI = blockIdx.x * blockDim.x + threadIdx.x;
    if (localI >= rows) return;
    int i = rowStart + localI;
    const float* pBrow = radBByTri + (size_t)i * (size_t)T;
    const float* pSrow = radBByTri + (size_t)sourceIndex * (size_t)T;

    float maxCorr = 0.0f;
    int bestT = 0;
    for (int t = 0; t < T; ++t) {
        float sum = 0.0f;
        for (int tt = t; tt < T; ++tt) {
            float pB = pBrow[tt];
            float pS = pSrow[tt - t];
            sum += pS * pB;
        }
        if (sum > maxCorr) {
            maxCorr = sum;
            bestT = t;
        }
    }
    distancesLocal[localI] = WAVE_SPEED * static_cast<float>(bestT);
}

__global__ void countNonzeroKijKernel(const float* __restrict__ kijT,
                                      size_t total, int* __restrict__ count) {
    __shared__ int shared[256];
    int tid = threadIdx.x;
    int localCount = 0;
    for (size_t p = (size_t)blockIdx.x * blockDim.x + tid;
         p < total;
         p += (size_t)gridDim.x * blockDim.x) {
        if (kijT[p] > EPSILON) ++localCount;
    }
    shared[tid] = localCount;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shared[tid] += shared[tid + s];
        __syncthreads();
    }
    if (tid == 0 && shared[0] != 0) {
        atomicAdd(count, shared[0]);
    }
}

__global__ void receivedEnergyKernel(const float* __restrict__ radB,
                                     int N, int T, int* __restrict__ count) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < (size_t)N;
         i += (size_t)gridDim.x * blockDim.x) {
        bool rec = false;
        for (int t = 0; t < T; ++t) {
            if (radB[(size_t)t * (size_t)N + i] > EPSILON) {
                rec = true;
                break;
            }
        }
        if (rec) atomicAdd(count, 1);
    }
}

// ============================================================================
// GPU Resource Management
// ============================================================================

#define CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while (0)

constexpr int FF_TILE_CAP = 8192;

struct TileBuffers {
    float* hTmp = nullptr;          // cap*64 row-major scratch
    float* hRnd[2] = {nullptr, nullptr};   // pinned, 64*cnt compact
    uint32_t* hPairI[2] = {nullptr, nullptr};
    uint32_t* hPairJ[2] = {nullptr, nullptr};
    uint32_t* tmpI = nullptr;
    uint32_t* tmpJ = nullptr;
    void* hPinned = nullptr;

    float* dRnd[2] = {nullptr, nullptr};
    uint32_t* dPairI[2] = {nullptr, nullptr};
    uint32_t* dPairJ[2] = {nullptr, nullptr};
    void* dPinned = nullptr;

    cudaStream_t stream = nullptr;
    cudaEvent_t ev[2] = {nullptr, nullptr};
    bool inUse[2] = {false, false};
    int curSlot = 0;

    void init(int cap) {
        hTmp = static_cast<float*>(std::malloc((size_t)cap * 64 * sizeof(float)));
        tmpI = static_cast<uint32_t*>(std::malloc((size_t)cap * sizeof(uint32_t)));
        tmpJ = static_cast<uint32_t*>(std::malloc((size_t)cap * sizeof(uint32_t)));
        if (!hTmp || !tmpI || !tmpJ) { fprintf(stderr, "Host allocation failed\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
        size_t rndBytes = (size_t)2 * cap * 64 * sizeof(float);
        size_t pairBytes = (size_t)2 * cap * sizeof(uint32_t);
        size_t totalHost = rndBytes + 2 * pairBytes;
        size_t totalDev = totalHost;
        CUDA_CHECK(cudaHostAlloc(&hPinned, totalHost, cudaHostAllocDefault));
        CUDA_CHECK(cudaMalloc(&dPinned, totalDev));
        char* hp = static_cast<char*>(hPinned);
        char* dp = static_cast<char*>(dPinned);
        for (int s = 0; s < 2; ++s) {
            hRnd[s] = reinterpret_cast<float*>(hp + (size_t)s * cap * 64 * sizeof(float));
            dRnd[s] = reinterpret_cast<float*>(dp + (size_t)s * cap * 64 * sizeof(float));
            hPairI[s] = reinterpret_cast<uint32_t*>(hp + rndBytes + (size_t)(2*s + 0) * cap * sizeof(uint32_t));
            hPairJ[s] = reinterpret_cast<uint32_t*>(hp + rndBytes + (size_t)(2*s + 1) * cap * sizeof(uint32_t));
            dPairI[s] = reinterpret_cast<uint32_t*>(dp + rndBytes + (size_t)(2*s + 0) * cap * sizeof(uint32_t));
            dPairJ[s] = reinterpret_cast<uint32_t*>(dp + rndBytes + (size_t)(2*s + 1) * cap * sizeof(uint32_t));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev[s], cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }

    void destroy() {
        if (stream) { cudaStreamSynchronize(stream); cudaStreamDestroy(stream); stream = nullptr; }
        for (int s = 0; s < 2; ++s) {
            if (ev[s]) { cudaEventDestroy(ev[s]); ev[s] = nullptr; }
        }
        if (dPinned) { cudaFree(dPinned); dPinned = nullptr; }
        if (hPinned) { cudaFreeHost(hPinned); hPinned = nullptr; }
        if (hTmp) { std::free(hTmp); hTmp = nullptr; }
        if (tmpI) { std::free(tmpI); tmpI = nullptr; }
        if (tmpJ) { std::free(tmpJ); tmpJ = nullptr; }
    }
};

struct GpuState {
    int device = 0;
    int N = 0;
    int T = 0;
    int rows = 0;
    GpuTri* d_triangles = nullptr;
    GpuNode* d_nodes = nullptr;
    int* d_triIdx = nullptr;
    float* d_centers = nullptr;
    float* d_areas = nullptr;
    float* d_kijRow = nullptr;
    float* d_kijT = nullptr;
    int* d_tauT = nullptr;
    float* d_radB = nullptr;
    float* d_radBByTri = nullptr;
    float* d_localDistances = nullptr;
    int* d_count = nullptr;
};

static GpuState g_gpu;
static std::vector<TileBuffers> g_ffCtx;

struct FlatOctreeHost {
    std::vector<GpuNode> nodes;
    std::vector<int> triIdx;

    int flatten(const Octree& node) {
        int myIdx = static_cast<int>(nodes.size());
        nodes.emplace_back();
        for (int c = 0; c < 8; ++c) nodes[myIdx].child[c] = -1;
        nodes[myIdx].cx = node.center.x;
        nodes[myIdx].cy = node.center.y;
        nodes[myIdx].cz = node.center.z;
        nodes[myIdx].hx = node.halfExtent.x;
        nodes[myIdx].hy = node.halfExtent.y;
        nodes[myIdx].hz = node.halfExtent.z;
        nodes[myIdx].triOffset = 0;
        nodes[myIdx].triCount = 0;

        if (!node.triangleIndices.empty()) {
            nodes[myIdx].triOffset = static_cast<int>(triIdx.size());
            nodes[myIdx].triCount = static_cast<int>(node.triangleIndices.size());
            for (size_t v : node.triangleIndices) triIdx.push_back(static_cast<int>(v));
            return myIdx;
        }
        for (int c = 0; c < 8; ++c) {
            if (node.children[c]) {
                int ci = flatten(*node.children[c]);
                nodes[myIdx].child[c] = ci;
            }
        }
        return myIdx;
    }
};

// ============================================================================
// Room Response Simulation State
// ============================================================================

struct SimulationState {
    size_t numTriangles = 0;
    size_t numTimesteps = 0;

    std::vector<Triangle> triangles;
    std::vector<val_t> areas;       // Area of each triangle
    std::vector<val_t> rho;         // Reflectivity (0.0 to 1.0)
    std::vector<Vec3> centers;      // Triangle centers
    std::vector<uint64_t> rowPrefix; // Prefix sum of non-culled pairs per row
    std::vector<val_t> distances;   // Computed distances from source
    std::vector<val_t> localDistances;

    Octree octree;                  // Spatial acceleration structure

    size_t sourceIndex = 0;
    size_t rowStart = 0;
    size_t rowRows = 0;

    long long nonZeroKijTotal = 0;
    int receivedEnergyTotal = 0;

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
    const size_t N = state.numTriangles;
    const size_t T = state.numTimesteps;

    if (g_rank == 0) {
        printf("Generated icosphere mesh with %zu triangles\n", N);
        printf("Building octree...\n");
    }

    // Build octree for spatial acceleration
    state.octree.build(state.triangles);

    // Initialize areas and centers
    state.areas.resize(N);
    state.centers.resize(N);
    for (size_t i = 0; i < N; ++i) {
        state.areas[i] = state.triangles[i].area();
        state.centers[i] = state.triangles[i].center();
    }

    // Initialize reflectivity
    state.rho.resize(N, reflectivity);

    // Partition triangle rows across MPI ranks (contiguous for exact RNG stream)
    state.rowStart = (size_t)g_rank * N / (size_t)g_size;
    size_t rowEnd = (size_t)(g_rank + 1) * N / (size_t)g_size;
    state.rowRows = rowEnd - state.rowStart;

    // Host distance arrays
    state.distances.resize(N, ZERO);
    state.localDistances.resize(state.rowRows, ZERO);

    // GPU setup: upload mesh, flat octree, constants, allocate work buffers
    g_gpu.N = static_cast<int>(N);
    g_gpu.T = static_cast<int>(T);
    g_gpu.rows = static_cast<int>(state.rowRows);

    std::vector<GpuTri> hostTris(N);
    for (size_t i = 0; i < N; ++i) {
        const Triangle& t = state.triangles[i];
        hostTris[i].a = {t.a.x, t.a.y, t.a.z};
        hostTris[i].b = {t.b.x, t.b.y, t.b.z};
        hostTris[i].c = {t.c.x, t.c.y, t.c.z};
        hostTris[i].n = {t._normal.x, t._normal.y, t._normal.z};
    }
    std::vector<float> hostCenters(N * 3);
    for (size_t i = 0; i < N; ++i) {
        hostCenters[i * 3 + 0] = state.centers[i].x;
        hostCenters[i * 3 + 1] = state.centers[i].y;
        hostCenters[i * 3 + 2] = state.centers[i].z;
    }

    FlatOctreeHost flat;
    if (N > 0) {
        flat.nodes.reserve(N * 2 + 16);
        flat.triIdx.reserve(N * 4 + 16);
        flat.flatten(state.octree);
    }
    if (flat.nodes.empty()) {
        GpuNode dummy{};
        for (int c = 0; c < 8; ++c) dummy.child[c] = -1;
        flat.nodes.push_back(dummy);
        flat.triIdx.push_back(0);
    }

    const size_t localMatElems = std::max<size_t>(1, state.rowRows * N);
    CUDA_CHECK(cudaMalloc((void**)&g_gpu.d_triangles, std::max<size_t>(1, N) * sizeof(GpuTri)));
    CUDA_CHECK(cudaMalloc((void**)&g_gpu.d_nodes, flat.nodes.size() * sizeof(GpuNode)));
    CUDA_CHECK(cudaMalloc((void**)&g_gpu.d_triIdx, flat.triIdx.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&g_gpu.d_centers, std::max<size_t>(1, N * 3) * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&g_gpu.d_areas, std::max<size_t>(1, N) * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&g_gpu.d_kijRow, localMatElems * sizeof(float)));
    g_gpu.d_kijT = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&g_gpu.d_tauT, localMatElems * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&g_gpu.d_radB, std::max<size_t>(1, T * N) * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&g_gpu.d_radBByTri, std::max<size_t>(1, T * N) * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&g_gpu.d_localDistances, std::max<size_t>(1, state.rowRows) * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&g_gpu.d_count, sizeof(int)));

    CUDA_CHECK(cudaMemcpy(g_gpu.d_triangles, hostTris.data(), N * sizeof(GpuTri), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_gpu.d_nodes, flat.nodes.data(), flat.nodes.size() * sizeof(GpuNode), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_gpu.d_triIdx, flat.triIdx.data(), flat.triIdx.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_gpu.d_centers, hostCenters.data(), N * 3 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_gpu.d_areas, state.areas.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(g_gpu.d_kijRow, 0, localMatElems * sizeof(float)));
    CUDA_CHECK(cudaMemset(g_gpu.d_tauT, 0, localMatElems * sizeof(int)));
    CUDA_CHECK(cudaMemset(g_gpu.d_radB, 0, std::max<size_t>(1, T * N) * sizeof(float)));

    // Prepare OpenMP/CUDA tile contexts before timed sections
    int maxThreads = omp_get_max_threads();
    g_numFfThreads = std::min(8, std::max(1, maxThreads));
    if (state.rowRows == 0) g_numFfThreads = 1;
    g_ffCtx.resize(g_numFfThreads);
    for (int t = 0; t < g_numFfThreads; ++t) {
        g_ffCtx[t].init(FF_TILE_CAP);
    }
}

void cleanupSimulation(SimulationState& state) {
    (void)state;
    for (auto& ctx : g_ffCtx) ctx.destroy();
    g_ffCtx.clear();
    cudaFree(g_gpu.d_triangles);
    cudaFree(g_gpu.d_nodes);
    cudaFree(g_gpu.d_triIdx);
    cudaFree(g_gpu.d_centers);
    cudaFree(g_gpu.d_areas);
    if (g_gpu.d_kijRow) cudaFree(g_gpu.d_kijRow);
    if (g_gpu.d_kijT) cudaFree(g_gpu.d_kijT);
    if (g_gpu.d_tauT) cudaFree(g_gpu.d_tauT);
    cudaFree(g_gpu.d_radB);
    cudaFree(g_gpu.d_radBByTri);
    cudaFree(g_gpu.d_localDistances);
    cudaFree(g_gpu.d_count);
    g_gpu = GpuState{};
}

// ============================================================================
// Precomputation Phase
// ============================================================================

void computeTimeDelays(SimulationState& state) {
    if (g_rank == 0) printf("Computing time delays (Tau)...\n");

    int rows = static_cast<int>(state.rowRows);
    if (rows > 0) {
        size_t total = (size_t)rows * state.numTriangles;
        int threads = 256;
        int blocks = static_cast<int>(std::min<size_t>(4096, (total + threads - 1) / threads));
        if (blocks < 1) blocks = 1;
        computeTauKernel<<<blocks, threads>>>(g_gpu.d_centers, static_cast<int>(state.numTriangles),
                                              static_cast<int>(state.rowStart), rows, g_gpu.d_tauT);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }
}

void computeFormFactors(SimulationState& state) {
    if (g_rank == 0) printf("Computing form factors (Kij)...\n");

    const int N = static_cast<int>(state.numTriangles);
    const int rows = static_cast<int>(state.rowRows);
    if (rows > 0) {
        uint64_t maxOff = 64ULL * state.rowPrefix[state.rowStart + state.rowRows];
        uint64_t maxB = maxOff / 624ULL;
        JumpTables jt;
        const JumpTables* jtPtr = nullptr;
        if (maxB > JumpTables::USE_THRESHOLD) {
            int bits = 64 - __builtin_clzll(maxB);
            jt.build(bits);
            jtPtr = &jt;
        }

        int numThreads = std::min(g_numFfThreads, rows);
        if (numThreads < 1) numThreads = 1;

        #pragma omp parallel num_threads(numThreads)
        {
            int tid = omp_get_thread_num();
            CUDA_CHECK(cudaSetDevice(g_gpu.device));
            size_t rStart = state.rowStart + (size_t)tid * (size_t)rows / (size_t)numThreads;
            size_t rEnd = state.rowStart + (size_t)(tid + 1) * (size_t)rows / (size_t)numThreads;
            if (rStart < rEnd) {
                TileBuffers& tb = g_ffCtx[tid];
                ExactMT mt(42);
                uint64_t off = 64ULL * state.rowPrefix[rStart];
                mt.advance(off, jtPtr);

                int cnt = 0;
                auto launchTile = [&](int tileCnt) {
                    if (tileCnt <= 0) return;
                    int s = tb.curSlot;
                    if (tb.inUse[s]) {
                        CUDA_CHECK(cudaEventSynchronize(tb.ev[s]));
                    }
                    // Transpose row-major [pair][64] to SoA [64][tileCnt]
                    for (int d = 0; d < 64; ++d) {
                        float* dst = tb.hRnd[s] + (size_t)d * (size_t)tileCnt;
                        for (int p = 0; p < tileCnt; ++p) {
                            dst[p] = tb.hTmp[(size_t)p * 64 + (size_t)d];
                        }
                    }
                    std::memcpy(tb.hPairI[s], tb.tmpI, (size_t)tileCnt * sizeof(uint32_t));
                    std::memcpy(tb.hPairJ[s], tb.tmpJ, (size_t)tileCnt * sizeof(uint32_t));

                    CUDA_CHECK(cudaMemcpyAsync(tb.dPairI[s], tb.hPairI[s], (size_t)tileCnt * sizeof(uint32_t),
                                               cudaMemcpyHostToDevice, tb.stream));
                    CUDA_CHECK(cudaMemcpyAsync(tb.dPairJ[s], tb.hPairJ[s], (size_t)tileCnt * sizeof(uint32_t),
                                               cudaMemcpyHostToDevice, tb.stream));
                    CUDA_CHECK(cudaMemcpyAsync(tb.dRnd[s], tb.hRnd[s], (size_t)tileCnt * 64 * sizeof(float),
                                               cudaMemcpyHostToDevice, tb.stream));

                    int blocks = (tileCnt + 255) / 256;
                    computeKijKernel<<<blocks, 256, 0, tb.stream>>>(
                        g_gpu.d_triangles, N, g_gpu.d_nodes, g_gpu.d_triIdx, 0,
                        tb.dPairI[s], tb.dPairJ[s], tb.dRnd[s], tileCnt,
                        static_cast<int>(state.rowStart), g_gpu.d_kijRow);
                    CUDA_CHECK(cudaGetLastError());
                    CUDA_CHECK(cudaEventRecord(tb.ev[s], tb.stream));
                    tb.inUse[s] = true;
                    tb.curSlot ^= 1;
                };

                for (size_t ii = rStart; ii < rEnd; ++ii) {
                    const Vec3 ni = state.triangles[ii]._normal;
                    for (size_t jj = 0; jj < state.numTriangles; ++jj) {
                        if (ii == jj) continue;
                        if (ni.dot(state.triangles[jj]._normal) > 0.99f) continue;

                        float* row = tb.hTmp + (size_t)cnt * 64;
                        for (int k = 0; k < 64; ++k) row[k] = mt.gen();
                        tb.tmpI[cnt] = static_cast<uint32_t>(ii);
                        tb.tmpJ[cnt] = static_cast<uint32_t>(jj);
                        ++cnt;
                        if (cnt == FF_TILE_CAP) {
                            launchTile(cnt);
                            cnt = 0;
                        }
                    }
                }
                launchTile(cnt);
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        for (int t = 0; t < numThreads; ++t) {
            g_ffCtx[t].inUse[0] = false;
            g_ffCtx[t].inUse[1] = false;
            g_ffCtx[t].curSlot = 0;
        }
    }

    // Count non-zero form factors if validation requested
    if (g_validate) {
        int localNonZero = 0;
        if (rows > 0) {
            size_t total = (size_t)rows * state.numTriangles;
            CUDA_CHECK(cudaMemset(g_gpu.d_count, 0, sizeof(int)));
            int threads = 256;
            int blocks = static_cast<int>(std::min<size_t>(4096, (total + threads - 1) / threads));
            if (blocks < 1) blocks = 1;
            countNonzeroKijKernel<<<blocks, threads>>>(g_gpu.d_kijRow, total, g_gpu.d_count);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(&localNonZero, g_gpu.d_count, sizeof(int), cudaMemcpyDeviceToHost));
        }
        long long globalNonZero = 0;
        MPI_Allreduce(&localNonZero, &globalNonZero, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        state.nonZeroKijTotal = globalNonZero;
    }
}

// ============================================================================
// Simulation Phase (Wave Propagation)
// ============================================================================

void runSimulation(SimulationState& state) {
    if (g_rank == 0) printf("Running wave propagation simulation...\n");

    const int N = static_cast<int>(state.numTriangles);
    const int T = static_cast<int>(state.numTimesteps);
    const int rows = static_cast<int>(state.rowRows);
    const int timeOff = static_cast<int>(state.numTimesteps / 2);
    const int sourceIndex = static_cast<int>(state.sourceIndex);
    const float rhoVal = state.rho.empty() ? 0.0f : state.rho[0];

    std::vector<float> sendBuf(std::max(1, rows), 0.0f);
    std::vector<float> recvBuf(std::max(1, N), 0.0f);
    std::vector<int> counts(g_size), displs(g_size);
    for (int r = 0; r < g_size; ++r) {
        size_t rs = (size_t)r * state.numTriangles / (size_t)g_size;
        size_t re = (size_t)(r + 1) * state.numTriangles / (size_t)g_size;
        counts[r] = static_cast<int>(re - rs);
        displs[r] = static_cast<int>(rs);
    }

    for (int t = 0; t < T; ++t) {
        if (rows > 0) {
            int threads = 256;
            int blocks = rows;
            simulateStepKernel<<<blocks, threads>>>(t, static_cast<int>(state.rowStart), rows,
                                                    N, T, g_gpu.d_kijRow, g_gpu.d_tauT,
                                                    g_gpu.d_areas, g_gpu.d_radB,
                                                    sourceIndex, timeOff, rhoVal);
            CUDA_CHECK(cudaGetLastError());
        }
        if (g_size > 1) {
            if (rows > 0) {
                CUDA_CHECK(cudaMemcpy(sendBuf.data(),
                                      g_gpu.d_radB + (size_t)t * (size_t)N + state.rowStart,
                                      (size_t)rows * sizeof(float), cudaMemcpyDeviceToHost));
            }
            MPI_Allgatherv(sendBuf.data(), rows, MPI_FLOAT,
                           recvBuf.data(), counts.data(), displs.data(), MPI_FLOAT,
                           MPI_COMM_WORLD);
            CUDA_CHECK(cudaMemcpy(g_gpu.d_radB + (size_t)t * (size_t)N,
                                  recvBuf.data(), (size_t)N * sizeof(float),
                                  cudaMemcpyHostToDevice));
        }
        if ((t + 1) % 10 == 0 || t + 1 == T) {
            if (g_rank == 0) printf("  Timestep %d/%d\n", t + 1, T);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    if (g_validate && g_rank == 0) {
        CUDA_CHECK(cudaMemset(g_gpu.d_count, 0, sizeof(int)));
        int threads = 256;
        int blocks = (N + threads - 1) / threads;
        if (blocks < 1) blocks = 1;
        receivedEnergyKernel<<<blocks, threads>>>(g_gpu.d_radB, N, T, g_gpu.d_count);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        int received = 0;
        CUDA_CHECK(cudaMemcpy(&received, g_gpu.d_count, sizeof(int), cudaMemcpyDeviceToHost));
        state.receivedEnergyTotal = received;
    }
}

// ============================================================================
// Distance Computation (Cross-Correlation)
// ============================================================================

void computeDistances(SimulationState& state) {
    if (g_rank == 0) printf("Computing distances via cross-correlation...\n");

    const int N = static_cast<int>(state.numTriangles);
    const int T = static_cast<int>(state.numTimesteps);
    const int rows = static_cast<int>(state.rowRows);
    const int sourceIndex = static_cast<int>(state.sourceIndex);

    // Transpose radB [T x N] -> radBByTri [N x T] for coalesced row reads
    if (N > 0 && T > 0) {
        dim3 block(32, 32);
        dim3 grid((static_cast<unsigned>(N) + 31) / 32, (static_cast<unsigned>(T) + 31) / 32);
        transposeFloatKernel<<<grid, block>>>(g_gpu.d_radB, g_gpu.d_radBByTri, T, N);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    if (rows > 0 && T > 0) {
        if (T <= 12000) {
            int threads = std::min(256, T);
            if (threads < 1) threads = 1;
            size_t smem = (size_t)T * sizeof(float);
            computeDistancesKernel<<<rows, threads, smem>>>(
                g_gpu.d_radBByTri, T, static_cast<int>(state.rowStart), rows,
                sourceIndex, g_gpu.d_localDistances);
        } else {
            int threads = 256;
            int blocks = (rows + threads - 1) / threads;
            computeDistancesKernelSlow<<<blocks, threads>>>(
                g_gpu.d_radBByTri, T, static_cast<int>(state.rowStart), rows,
                sourceIndex, g_gpu.d_localDistances);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(state.localDistances.data(), g_gpu.d_localDistances,
                              (size_t)rows * sizeof(float), cudaMemcpyDeviceToHost));
    } else if (rows > 0) {
        std::fill(state.localDistances.begin(), state.localDistances.end(), ZERO);
    }

    // Gather distances to root
    if (g_size > 1) {
        std::vector<int> counts(g_size), displs(g_size);
        for (int r = 0; r < g_size; ++r) {
            size_t rs = (size_t)r * state.numTriangles / (size_t)g_size;
            size_t re = (size_t)(r + 1) * state.numTriangles / (size_t)g_size;
            counts[r] = static_cast<int>(re - rs);
            displs[r] = static_cast<int>(rs);
        }
        MPI_Gatherv(state.localDistances.data(), rows, MPI_FLOAT,
                    state.distances.data(), counts.data(), displs.data(), MPI_FLOAT,
                    0, MPI_COMM_WORLD);
    } else {
        if (rows > 0) {
            std::memcpy(state.distances.data(), state.localDistances.data(),
                        (size_t)rows * sizeof(float));
        }
    }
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
    int receivedEnergy = state.receivedEnergyTotal;
    printf("  Triangles receiving energy: %d/%zu\n", receivedEnergy, state.numTriangles);

    if (receivedEnergy == 0) {
        printf("  ERROR: No triangles received energy - simulation failed\n");
        return false;
    }

    // Check Kij matrix (should have some non-zero entries)
    int nonZeroKij = static_cast<int>(state.nonZeroKijTotal);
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

    if (g_rank != 0) {
        FILE* f = freopen("/dev/null", "w", stdout);
        (void)f;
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
    g_validate = validate;

    // Assign one GPU per process in a node-shared manner
    int localRank = g_rank;
    MPI_Comm localComm;
    if (MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &localComm) == MPI_SUCCESS) {
        MPI_Comm_rank(localComm, &localRank);
        MPI_Comm_free(&localComm);
    }
    int devCount = 0;
    cudaError_t ce = cudaGetDeviceCount(&devCount);
    if (ce != cudaSuccess || devCount <= 0) {
        if (g_rank == 0) fprintf(stderr, "CUDA device unavailable: %s\n", cudaGetErrorString(ce));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int deviceId = localRank % devCount;
    CUDA_CHECK(cudaSetDevice(deviceId));
    g_gpu.device = deviceId;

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

    MPI_Barrier(MPI_COMM_WORLD);
    auto startPre = std::chrono::high_resolution_clock::now();

    const size_t N = state.numTriangles;
    // Prefix count of non-culled (consumes RNG) pairs, computed once on root
    // with OpenMP and broadcast so every rank can reproduce the exact stream.
    state.rowPrefix.resize(N + 1, 0);
    if (g_rank == 0) {
        std::vector<int> counts(N, 0);
        #pragma omp parallel for schedule(static)
        for (long long ii = 0; ii < (long long)N; ++ii) {
            const Vec3 ni = state.triangles[(size_t)ii]._normal;
            int c = 0;
            for (size_t j = 0; j < N; ++j) {
                if (ni.dot(state.triangles[j]._normal) <= 0.99f) ++c;
            }
            counts[(size_t)ii] = c;
        }
        uint64_t acc = 0;
        state.rowPrefix[0] = 0;
        for (size_t i = 0; i < N; ++i) {
            acc += static_cast<uint64_t>(counts[i]);
            state.rowPrefix[i + 1] = acc;
        }
    }
    MPI_Bcast(state.rowPrefix.data(), static_cast<int>(N + 1), MPI_UINT64_T, 0, MPI_COMM_WORLD);

    computeTimeDelays(state);
    MPI_Barrier(MPI_COMM_WORLD);
    computeFormFactors(state);
    MPI_Barrier(MPI_COMM_WORLD);

    auto endPre = std::chrono::high_resolution_clock::now();
    auto preDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endPre - startPre).count();

    printf("Precomputation time: %ld ms\n", preDuration);
    printf("  Progress: %zu/%zu triangles\n", state.numTriangles, state.numTriangles);
    printf("\n");

    // Simulation
    MPI_Barrier(MPI_COMM_WORLD);
    auto startSim = std::chrono::high_resolution_clock::now();

    runSimulation(state);

    MPI_Barrier(MPI_COMM_WORLD);
    auto endSim = std::chrono::high_resolution_clock::now();
    auto simDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endSim - startSim).count();

    printf("Simulation time: %ld ms\n", simDuration);
    printf("\n");

    // Distance computation
    MPI_Barrier(MPI_COMM_WORLD);
    auto startDist = std::chrono::high_resolution_clock::now();

    computeDistances(state);

    MPI_Barrier(MPI_COMM_WORLD);
    auto endDist = std::chrono::high_resolution_clock::now();
    auto distDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endDist - startDist).count();

    printf("Distance computation time: %ld ms\n", distDuration);
    printf("\n");

    // Total time
    long totalTime = preDuration + simDuration + distDuration;
    MPI_Allreduce(MPI_IN_PLACE, &totalTime, 1, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);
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
    if (printResults && g_rank == 0) {
        // Convert distances to double for output
        std::vector<double> distData(state.distances.begin(), state.distances.end());
        print_results(distData, "Distances");
    }

    // Validation (only root owns the complete gathered distance vector)
    if (validate) {
        int ok = 1;
        if (g_rank == 0) {
            ok = validateResults(state) ? 1 : 0;
        }
        MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (!ok) {
            cleanupSimulation(state);
            MPI_Finalize();
            return 1;
        }
    }

    cleanupSimulation(state);
    MPI_Finalize();
    return 0;
}
