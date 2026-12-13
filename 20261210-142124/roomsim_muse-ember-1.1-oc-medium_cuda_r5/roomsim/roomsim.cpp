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

#include <cfloat>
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
}

// ============================================================================
// CUDA GPU implementation
// ============================================================================

struct TriGPU {
    float ax, ay, az, bx, by, bz, cx, cy, cz, nx, ny, nz;
};

struct NodeGPU {
    float ccx, ccy, ccz, hx, hy, hz;
    int child[8];
    int triStart;
    int triCount;
    int subtreeEnd;  // preorder index just past this subtree (stackless traversal)
};

static TriGPU* d_tris = nullptr;
static NodeGPU* d_nodes = nullptr;
static uint32_t* d_triRefs = nullptr;
static float* d_kij = nullptr;
static int* d_tau = nullptr;
static float* d_areas = nullptr;
static float* d_rho = nullptr;
static float* d_radE = nullptr;
static float* d_radB = nullptr;
static float* d_distances = nullptr;
static size_t d_Nalloc = 0;
static int d_numNodes = 0;

static int flattenOctreeRec(const Octree* node, std::vector<NodeGPU>& nodes,
                             std::vector<uint32_t>& refs) {
    int myIdx = static_cast<int>(nodes.size());
    nodes.push_back(NodeGPU());
    nodes[myIdx].ccx = node->center.x; nodes[myIdx].ccy = node->center.y; nodes[myIdx].ccz = node->center.z;
    nodes[myIdx].hx = node->halfExtent.x; nodes[myIdx].hy = node->halfExtent.y; nodes[myIdx].hz = node->halfExtent.z;
    for (int i = 0; i < 8; ++i) nodes[myIdx].child[i] = -1;
    nodes[myIdx].triStart = static_cast<int>(refs.size());
    nodes[myIdx].triCount = static_cast<int>(node->triangleIndices.size());
    nodes[myIdx].subtreeEnd = myIdx + 1;
    for (size_t idx : node->triangleIndices) refs.push_back(static_cast<uint32_t>(idx));
    int total = 1;
    for (int i = 0; i < 8; ++i) {
        if (node->children[i]) {
            nodes[myIdx].child[i] = static_cast<int>(nodes.size());
            total += flattenOctreeRec(node->children[i].get(), nodes, refs);
        }
    }
    nodes[myIdx].subtreeEnd = myIdx + total;
    return total;
}

// Bit-exact replica of std::mt19937 + std::uniform_real_distribution<float>(0,1)
// (libstdc++ converts each 32-bit draw x as (float)x * 2^-32), written as plain loops
// because nvcc's host compilation of the std::mt19937 names is several times slower.
struct FastMT19937 {
    uint32_t mt[624];
    int idx;
    explicit FastMT19937(uint32_t seed) : idx(624) {
        mt[0] = seed;
        for (int i = 1; i < 624; ++i)
            mt[i] = 1812433253u * (mt[i - 1] ^ (mt[i - 1] >> 30)) + static_cast<uint32_t>(i);
    }
    void twist() {
        for (int i = 0; i < 227; ++i) {
            uint32_t y = (mt[i] & 0x80000000u) | (mt[i + 1] & 0x7fffffffu);
            mt[i] = mt[i + 397] ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
        }
        for (int i = 227; i < 623; ++i) {
            uint32_t y = (mt[i] & 0x80000000u) | (mt[i + 1] & 0x7fffffffu);
            mt[i] = mt[i - 227] ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
        }
        uint32_t y = (mt[623] & 0x80000000u) | (mt[0] & 0x7fffffffu);
        mt[623] = mt[396] ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
        idx = 0;
    }
    uint32_t next() {
        if (idx >= 624) twist();
        uint32_t y = mt[idx++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        y ^= (y >> 18);
        return y;
    }
    float nextFloat() { return static_cast<float>(next()) * (1.0f / 4294967296.0f); }
};

static void ensureDeviceBuffers(const SimulationState& state) {
    size_t N = state.numTriangles;
    if (d_Nalloc == N && d_tris) return;
    // Free any previous (process runs one simulation, but keep this correct).
    if (d_tris) cudaFree(d_tris);
    if (d_nodes) cudaFree(d_nodes);
    if (d_triRefs) cudaFree(d_triRefs);
    if (d_kij) cudaFree(d_kij);
    if (d_tau) cudaFree(d_tau);
    if (d_areas) cudaFree(d_areas);
    if (d_rho) cudaFree(d_rho);
    if (d_radE) cudaFree(d_radE);
    if (d_radB) cudaFree(d_radB);
    if (d_distances) cudaFree(d_distances);
    d_tris = nullptr; d_nodes = nullptr; d_triRefs = nullptr; d_kij = nullptr;
    d_tau = nullptr; d_areas = nullptr; d_rho = nullptr; d_radE = nullptr;
    d_radB = nullptr; d_distances = nullptr;

    std::vector<TriGPU> tris(N);
    for (size_t i = 0; i < N; ++i) {
        const Triangle& t = state.triangles[i];
        tris[i] = {t.a.x, t.a.y, t.a.z, t.b.x, t.b.y, t.b.z,
                   t.c.x, t.c.y, t.c.z, t._normal.x, t._normal.y, t._normal.z};
    }
    CUDA_CHECK(cudaMalloc(&d_tris, N * sizeof(TriGPU)));
    CUDA_CHECK(cudaMemcpy(d_tris, tris.data(), N * sizeof(TriGPU), cudaMemcpyHostToDevice));

    std::vector<NodeGPU> nodes;
    std::vector<uint32_t> refs;
    nodes.reserve(4096);
    if (N > 0) flattenOctreeRec(&state.octree, nodes, refs);
    d_numNodes = static_cast<int>(nodes.size());
    CUDA_CHECK(cudaMalloc(&d_nodes, nodes.size() * sizeof(NodeGPU)));
    CUDA_CHECK(cudaMemcpy(d_nodes, nodes.data(), nodes.size() * sizeof(NodeGPU), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_triRefs, std::max<size_t>(refs.size(), 1) * sizeof(uint32_t)));
    if (!refs.empty())
        CUDA_CHECK(cudaMemcpy(d_triRefs, refs.data(), refs.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMalloc(&d_kij, N * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tau, N * N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_areas, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_areas, state.areas.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_rho, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_rho, state.rho.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_radE, state.numTimesteps * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_radE, state.radE.data(), state.numTimesteps * N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_radB, state.numTimesteps * N * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_radB, 0, state.numTimesteps * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_distances, N * sizeof(float)));
    d_Nalloc = N;
}

// --- device helpers ---
__device__ __forceinline__ float3 vsub(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ float vdot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ float3 vcross(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - b.x * a.y);
}
__device__ __forceinline__ float3 vadd(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ float3 vmul(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }

__device__ __forceinline__ float rayTriDev(float3 orig, float3 dir, float3 v0, float3 v1, float3 v2) {
    float3 e1 = vsub(v1, v0);
    float3 e2 = vsub(v2, v0);
    float3 pvec = vcross(dir, e2);
    float det = vdot(e1, pvec);
    if (fabsf(det) < EPSILON) return FLT_MAX;
    float invDet = 1.0f / det;
    float3 tvec = vsub(orig, v0);
    float u = vdot(tvec, pvec) * invDet;
    if (u < 0.0f || u > 1.0f) return FLT_MAX;
    float3 qvec = vcross(tvec, e1);
    float v = vdot(dir, qvec) * invDet;
    if (v < 0.0f || u + v > 1.0f) return FLT_MAX;
    return vdot(e2, qvec) * invDet;
}

__device__ __forceinline__ bool rayBoxDev(float3 p1, float3 p2, const NodeGPU& nd) {
    float3 d = vmul(vsub(p2, p1), 0.5f);
    float3 c = vsub(vadd(p1, d), make_float3(nd.ccx, nd.ccy, nd.ccz));
    float adx = fabsf(d.x), ady = fabsf(d.y), adz = fabsf(d.z);
    if (fabsf(c.x) > nd.hx + adx) return false;
    if (fabsf(c.y) > nd.hy + ady) return false;
    if (fabsf(c.z) > nd.hz + adz) return false;
    if (fabsf(d.y * c.z - d.z * c.y) > nd.hy * adz + nd.hz * ady + EPSILON) return false;
    if (fabsf(d.z * c.x - d.x * c.z) > nd.hz * adx + nd.hx * adz + EPSILON) return false;
    if (fabsf(d.x * c.y - d.y * c.x) > nd.hx * ady + nd.hy * adx + EPSILON) return false;
    return true;
}

__device__ __forceinline__ bool isBlockedDev(float3 from, float3 to, const NodeGPU* __restrict__ nodes,
                                             const uint32_t* __restrict__ refs, const TriGPU* __restrict__ tris,
                                             int numNodes, int srcIdx, int dstIdx) {
    float3 dir = vsub(to, from);
    float rayLen = sqrtf(vdot(dir, dir));
    if (rayLen < EPSILON) return true;
    float3 dirNorm = vmul(dir, 1.0f / rayLen);
    // Stackless DFS over preorder-flattened octree: if a node's box misses the segment,
    // skip its whole subtree (subtreeEnd); otherwise visit it (leaves test their triangles).
    int u = 0;
    while (u < numNodes) {
        const NodeGPU nd = nodes[u];
        if (!rayBoxDev(from, to, nd)) { u = nd.subtreeEnd; continue; }
        if (nd.triCount > 0) {
            for (int k = 0; k < nd.triCount; ++k) {
                int idx = static_cast<int>(__ldg(&refs[nd.triStart + k]));
                if (idx == srcIdx || idx == dstIdx) continue;
                const TriGPU& tt = tris[idx];
                float dist = rayTriDev(from, dirNorm, make_float3(tt.ax, tt.ay, tt.az),
                                       make_float3(tt.bx, tt.by, tt.bz), make_float3(tt.cx, tt.cy, tt.cz));
                if (dist > EPSILON && dist < rayLen - EPSILON) return true;
            }
        }
        ++u;
    }
    return false;
}

__global__ void tauKernel(const TriGPU* __restrict__ tris, int* __restrict__ tau, int N) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= N || j >= N) return;
    if (i == j) { tau[i * N + j] = 0; return; }
    const TriGPU& ti = tris[i];
    const TriGPU& tj = tris[j];
    float3 ci = make_float3((ti.ax + ti.bx + ti.cx) / 3.0f, (ti.ay + ti.by + ti.cy) / 3.0f, (ti.az + ti.bz + ti.cz) / 3.0f);
    float3 cj = make_float3((tj.ax + tj.bx + tj.cx) / 3.0f, (tj.ay + tj.by + tj.cy) / 3.0f, (tj.az + tj.bz + tj.cz) / 3.0f);
    float3 d = vsub(ci, cj);
    float dist = sqrtf(vdot(d, d));
    tau[i * N + j] = static_cast<int>(ceilf(dist * INV_WAVE_SPEED));
}

// One thread per emitter j for a single receiver row. randBuf holds, in transposed layout
// [N][64] per-emitter layout, the exact uniform draws in the original sequential order
// (row-major over i, then j, then ray, then uI/vI/uJ/vJ), skipping culled/diagonal pairs.
// Chunk kernel: QB receiver rows x all emitters. randBuf layout [localRow][j][64] holds the
// exact uniform draws in original sequential order (skipping culled/diagonal pairs).
__global__ void formFactorChunkKernel(const TriGPU* __restrict__ tris, const NodeGPU* __restrict__ nodes,
                                      const uint32_t* __restrict__ refs, float* __restrict__ kij,
                                      int N, int row0, int rows, int numNodes,
                                      const float* __restrict__ randBuf) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int li = blockIdx.y * blockDim.y + threadIdx.y;
    if (j >= N || li >= rows) return;
    int i = row0 + li;
    float* out = &kij[i * N + j];
    if (j == i) { *out = ZERO; return; }
    TriGPU ti = tris[i];
    TriGPU tj = tris[j];
    float3 ni = make_float3(ti.nx, ti.ny, ti.nz);
    float3 nj = make_float3(tj.nx, tj.ny, tj.nz);
    if (vdot(ni, nj) > 0.99f) { *out = ZERO; return; }

    float3 ai = make_float3(ti.ax, ti.ay, ti.az), bi = make_float3(ti.bx, ti.by, ti.bz), ci = make_float3(ti.cx, ti.cy, ti.cz);
    float3 aj = make_float3(tj.ax, tj.ay, tj.az), bj = make_float3(tj.bx, tj.by, tj.bz), cj = make_float3(tj.cx, tj.cy, tj.cz);
    float3 abI = vsub(bi, ai), acI = vsub(ci, ai);
    float3 abJ = vsub(bj, aj), acJ = vsub(cj, aj);
    const float* myRand = &randBuf[((size_t)li * N + j) * (NUM_RAYS * 4)];

    float sum = ZERO;
    for (int r = 0; r < NUM_RAYS; ++r) {
        float4 rv = reinterpret_cast<const float4*>(myRand + r * 4)[0];
        float uI = rv.x, vI = rv.y;
        if (uI + vI > 1.0f) { uI = 1.0f - uI; vI = 1.0f - vI; }
        float uJ = rv.z, vJ = rv.w;
        if (uJ + vJ > 1.0f) { uJ = 1.0f - uJ; vJ = 1.0f - vJ; }
        float3 pI = vadd(ai, vadd(vmul(abI, uI), vmul(acI, vI)));
        float3 pJ = vadd(aj, vadd(vmul(abJ, uJ), vmul(acJ, vJ)));

        if (isBlockedDev(pI, pJ, nodes, refs, tris, numNodes, i, j)) continue;

        float3 v = vsub(pJ, pI);
        float distSqr = vdot(v, v);
        if (distSqr < EPSILON) continue;
        float invNorm = 1.0f / sqrtf(distSqr);
        float cosI = fmaxf(ZERO, vdot(v, ni) * invNorm);
        float cosJ = fmaxf(ZERO, -vdot(v, nj) * invNorm);
        if (cosI <= ZERO || cosJ <= ZERO) continue;
        sum += (cosI * cosJ) / (PI * distSqr);
    }
    *out = sum * INV_NUM_RAYS;
}

// Tiled wave-propagation kernel: one block per SIM_BI receiver rows, sweeping all emitters
// in SIM_BJ chunks. Sum order over j is preserved (ascending), matching sequential algorithm.
// Launched once per timestep (timesteps are inherently sequential).
#define SIM_BI 64
#define SIM_BJ 32
__global__ void simKernel(const float* __restrict__ kij, const int* __restrict__ tau,
                          const float* __restrict__ areas, const float* __restrict__ rho,
                          const float* __restrict__ radE, float* __restrict__ radB,
                          int N, int t) {
    __shared__ float sW[SIM_BI][SIM_BJ];
    __shared__ unsigned char sTau[SIM_BI][SIM_BJ];
    __shared__ float sHist[64][SIM_BJ];
    int tid = threadIdx.x;
    int i0 = blockIdx.x * SIM_BI;
    int numTimes = min(t, 63) + 1;
    int t0 = t - numTimes + 1;
    float sumB = ZERO;
    bool isRow = (tid < SIM_BI);
    int gi = i0 + tid;
    for (int j0 = 0; j0 < N; j0 += SIM_BJ) {
        for (int e = tid; e < SIM_BI * SIM_BJ; e += (int)blockDim.x) {
            int r = e / SIM_BJ, c = e % SIM_BJ;
            int rgi = i0 + r, gj = j0 + c;
            if (rgi < N && gj < N) {
                float kv = __ldg(&kij[rgi * N + gj]);
                sW[r][c] = (kv > ZERO) ? fminf(kv * __ldg(&areas[gj]), ONE) : ZERO;
                int tv = __ldg(&tau[rgi * N + gj]);
                sTau[r][c] = tv > 255 ? 255 : static_cast<unsigned char>(tv);
            } else { sW[r][c] = ZERO; sTau[r][c] = 0; }
        }
        int histTotal = numTimes * SIM_BJ;
        for (int e = tid; e < histTotal; e += (int)blockDim.x) {
            int r = e / SIM_BJ, c = e % SIM_BJ;
            int gj = j0 + c;
            sHist[r][c] = (gj < N) ? radB[(t0 + r) * N + gj] : ZERO;
        }
        __syncthreads();
        if (isRow && gi < N) {
            #pragma unroll
            for (int c = 0; c < SIM_BJ; ++c) {
                float w = sW[tid][c];
                if (w <= ZERO) continue;
                int d = sTau[tid][c];
                if (t < d) continue;
                float radJ;
                if (d < 64) radJ = sHist[t - d - t0][c];
                else radJ = radB[(t - d) * N + (j0 + c)];
                if (radJ <= ZERO) continue;
                sumB += w * radJ;
            }
        }
        __syncthreads();
    }
    if (isRow && gi < N) {
        radB[t * N + gi] = __ldg(&rho[gi]) * sumB + __ldg(&radE[t * N + gi]);
    }
}

__global__ void distKernel(const float* __restrict__ radB, float* __restrict__ dist,
                           int N, int T, int src) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float maxCorr = ZERO;
    int bestT = 0;
    for (int lag = 0; lag < T; ++lag) {
        float sum = ZERO;
        for (int tt = lag; tt < T; ++tt) {
            float pS = __ldg(&radB[(tt - lag) * N + src]);
            float pB = radB[tt * N + i];
            sum += pS * pB;
        }
        if (sum > maxCorr) { maxCorr = sum; bestT = lag; }
    }
    dist[i] = WAVE_SPEED * static_cast<float>(bestT);
}

// ============================================================================
// Precomputation Phase
// ============================================================================

void computeFormFactors(SimulationState& state) {
    printf("Computing form factors (Kij)...\n");
    ensureDeviceBuffers(state);
    int N = static_cast<int>(state.numTriangles);
    if (N == 0) return;

    // Exact sequential draws are produced on the CPU (single mt19937 stream, in the
    // original order, skipping diagonal/culled pairs) in chunks of receiver rows.
    // Two pinned/device buffer pairs are double-buffered: generating chunk c+1 overlaps
    // GPU evaluation of chunk c. Chunk size keeps each draw buffer <= 64 MiB.
    int QB = static_cast<int>(16777216ULL / (static_cast<unsigned long long>(N) * NUM_RAYS * 4));
    QB = std::max(1, std::min(64, QB));
    size_t chunkBytes = static_cast<size_t>(QB) * N * NUM_RAYS * 4 * sizeof(float);
    float* hbuf[2] = {nullptr, nullptr};
    float* dbuf[2] = {nullptr, nullptr};
    cudaEvent_t ev[2] = {nullptr, nullptr};
    for (int b = 0; b < 2; ++b) {
        CUDA_CHECK(cudaMallocHost(&hbuf[b], chunkBytes));
        CUDA_CHECK(cudaMalloc(&dbuf[b], chunkBytes));
        CUDA_CHECK(cudaEventCreate(&ev[b]));
    }

    FastMT19937 rng(42);  // sequence identical to the original RandomGenerator(42)
    std::vector<float> nrmx(N), nrmy(N), nrmz(N);
    for (int i = 0; i < N; ++i) {
        nrmx[i] = state.triangles[i].normal().x;
        nrmy[i] = state.triangles[i].normal().y;
        nrmz[i] = state.triangles[i].normal().z;
    }
    int chunkSeq = 0;
    for (int row0 = 0; row0 < N; row0 += QB, ++chunkSeq) {
        int rows = std::min(QB, N - row0);
        int b = chunkSeq & 1;
        if (chunkSeq >= 2) CUDA_CHECK(cudaEventSynchronize(ev[b]));
        float* hb = hbuf[b];
        for (int li = 0; li < rows; ++li) {
            int i = row0 + li;
            float nix = nrmx[i], niy = nrmy[i], niz = nrmz[i];
            float* rowDst = &hb[static_cast<size_t>(li) * N * NUM_RAYS * 4];
            for (int j = 0; j < N; ++j) {
                if (j == i) continue;
                if (nix * nrmx[j] + niy * nrmy[j] + niz * nrmz[j] > 0.99f) continue;
                float* dst = &rowDst[static_cast<size_t>(j) * NUM_RAYS * 4];
                for (int r = 0; r < NUM_RAYS * 4; ++r) *dst++ = rng.nextFloat();
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(dbuf[b], hb, chunkBytes, cudaMemcpyHostToDevice));
        dim3 block(16, 16);
        dim3 grid((N + block.x - 1) / block.x, (rows + block.y - 1) / block.y);
        formFactorChunkKernel<<<grid, block>>>(d_tris, d_nodes, d_triRefs, d_kij, N, row0, rows, d_numNodes, dbuf[b]);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev[b]));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int b = 0; b < 2; ++b) {
        cudaFreeHost(hbuf[b]);
        cudaFree(dbuf[b]);
        cudaEventDestroy(ev[b]);
    }
    CUDA_CHECK(cudaMemcpy(state.kij.data(), d_kij, (size_t)N * N * sizeof(float), cudaMemcpyDeviceToHost));
}

void computeTimeDelays(SimulationState& state) {
    printf("Computing time delays (Tau)...\n");
    ensureDeviceBuffers(state);
    int N = static_cast<int>(state.numTriangles);
    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (N + block.y - 1) / block.y);
    tauKernel<<<grid, block>>>(d_tris, d_tau, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(state.tau.data(), d_tau, (size_t)N * N * sizeof(int), cudaMemcpyDeviceToHost));
}

// ============================================================================
// Simulation Phase (Wave Propagation)
// ============================================================================

void runSimulation(SimulationState& state) {
    printf("Running wave propagation simulation...\n");
    ensureDeviceBuffers(state);
    int N = static_cast<int>(state.numTriangles);
    int T = static_cast<int>(state.numTimesteps);
    int blocks = (N + SIM_BI - 1) / SIM_BI;
    for (int t = 0; t < T; ++t) {
        simKernel<<<blocks, 256>>>(d_kij, d_tau, d_areas, d_rho, d_radE, d_radB, N, t);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(state.radB.data(), d_radB, (size_t)T * N * sizeof(float), cudaMemcpyDeviceToHost));
}

// ============================================================================
// Distance Computation (Cross-Correlation)
// ============================================================================

void computeDistances(SimulationState& state) {
    printf("Computing distances via cross-correlation...\n");
    ensureDeviceBuffers(state);
    int N = static_cast<int>(state.numTriangles);
    int T = static_cast<int>(state.numTimesteps);
    int src = static_cast<int>(state.sourceIndex);
    distKernel<<<(N + 255) / 256, 256>>>(d_radB, d_distances, N, T, src);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(state.distances.data(), d_distances, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost));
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
