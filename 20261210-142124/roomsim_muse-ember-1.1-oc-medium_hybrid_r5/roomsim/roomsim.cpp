/**
 * Room Response Simulation Benchmark
 * 
 * This is a simplified, hybrid MPI + OpenMP + CUDA implementation of room impulse response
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

#include "../common/results_output.hpp"

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>

#define HD __host__ __device__
#define HD_ALWAYS __host__ __device__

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

    HD constexpr Vec3() : x(0), y(0), z(0) {}
    HD constexpr Vec3(val_t x, val_t y, val_t z) : x(x), y(y), z(z) {}
    HD explicit constexpr Vec3(val_t v) : x(v), y(v), z(v) {}

    HD Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    HD Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    HD Vec3 operator*(val_t s) const { return {x * s, y * s, z * s}; }
    HD Vec3 operator/(val_t s) const { return {x / s, y / s, z / s}; }
    HD Vec3 operator-() const { return {-x, -y, -z}; }

    HD val_t dot(const Vec3& o) const { return x * o.x + y * o.y + z * o.z; }
    HD Vec3 cross(const Vec3& o) const {
        return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
    }

    HD val_t squaredNorm() const { return x * x + y * y + z * z; }
    HD val_t norm() const { return sqrtf(squaredNorm()); }
    HD Vec3 normalized() const {
        val_t n = norm();
        return n > EPSILON ? *this / n : Vec3();
    }

    HD bool operator==(const Vec3& o) const {
        return fabsf(x - o.x) < EPSILON && fabsf(y - o.y) < EPSILON && fabsf(z - o.z) < EPSILON;
    }
};

struct Triangle {
    Vec3 a, b, c;
    Vec3 _normal;

    HD Triangle() = default;
    HD Triangle(const Vec3& a, const Vec3& b, const Vec3& c)
        : a(a), b(b), c(c), _normal((b - a).cross(c - a).normalized()) {}

    HD Vec3 center() const { return (a + b + c) / 3.0f; }
    HD Vec3 normal() const { return _normal; }

    HD val_t area() const {
        Vec3 ab = b - a;
        Vec3 ac = c - a;
        return 0.5f * ab.cross(ac).norm();
    }

    HD bool operator==(const Triangle& o) const { return a == o.a && b == o.b && c == o.c; }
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
    void discard(uint64_t n) { rng.discard((unsigned long long)n); }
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

HD val_t rayTriangleIntersect(const Vec3& orig, const Vec3& dir,
                            const Vec3& v0, const Vec3& v1, const Vec3& v2) {
    Vec3 e1 = v1 - v0;
    Vec3 e2 = v2 - v0;
    Vec3 pvec = dir.cross(e2);
    val_t det = e1.dot(pvec);

    if (fabsf(det) < EPSILON) return 1e30f;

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
HD val_t cosPhi(const Vec3& v, const Vec3& normal) {
    val_t vNorm = v.norm();
    if (vNorm <= EPSILON) return ZERO;
    val_t c = v.dot(normal) / vNorm; return c > ZERO ? c : ZERO;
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

HD int computeTau(const Triangle& triI, const Triangle& triJ) {
    val_t dist = (triI.center() - triJ.center()).norm();
    return static_cast<int>(ceilf(dist * INV_WAVE_SPEED));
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
    std::vector<val_t> kij;         // Form factors (N x N, full; assembled on rank 0 only)
    std::vector<int> tau;           // (kept for layout compatibility; tau lives on device)
    std::vector<val_t> radE;        // Emission radiosity (T x N matrix, replicated)
    std::vector<val_t> radB;        // Reflected radiosity (T x N matrix, replicated via MPI)
    std::vector<val_t> distances;   // Computed distances from source (full on rank 0)

    // MPI-distributed slices owned by this rank (contiguous row block)
    int localStart = 0;
    int localRows = 0;
    std::vector<val_t> kijLocal;        // localRows x N (host copy of device slice)
    std::vector<val_t> distancesLocal;  // localRows
    std::vector<uint64_t> rowRngOffsets; // N+1: MT19937 draws consumed before each row

    Octree octree;                  // Spatial acceleration structure

    size_t sourceIndex;

    size_t idx2d(size_t i, size_t j) const { return i * numTriangles + j; }
    size_t idxTN(size_t t, size_t n) const { return t * numTriangles + n; }
};

// ============================================================================
// Initialization
// ============================================================================

void initializeSimulation(SimulationState& state, int subdivisions, size_t timesteps,
                          size_t sourceIdx, val_t reflectivity,
                          int mpiRank, int mpiSize) {
    // Generate mesh (identical on every rank)
    IcosphereMesh mesh(subdivisions, 10.0f);  // Radius 10 units
    state.triangles = std::move(mesh.triangles);
    state.numTriangles = state.triangles.size();
    state.numTimesteps = timesteps;
    state.sourceIndex = sourceIdx % state.numTriangles;

    // Balanced contiguous row partition across MPI ranks
    {
        size_t N = state.numTriangles;
        size_t base = N / (size_t)mpiSize;
        size_t rem = N % (size_t)mpiSize;
        size_t start = (size_t)mpiRank * base + std::min(rem, (size_t)mpiRank);
        size_t cnt = base + ((size_t)mpiRank < rem ? 1 : 0);
        state.localStart = (int)start;
        state.localRows = (int)cnt;
    }

    if (mpiRank == 0) printf("Generated icosphere mesh with %zu triangles\n", state.numTriangles);

    // Build octree for spatial acceleration (identical on every rank)
    if (mpiRank == 0) printf("Building octree...\n");
    state.octree.build(state.triangles);

    // Initialize areas (OpenMP-parallel over triangles)
    state.areas.resize(state.numTriangles);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < state.numTriangles; ++i) {
        state.areas[i] = state.triangles[i].area();
    }

    // Initialize reflectivity
    state.rho.resize(state.numTriangles, reflectivity);

    // Distributed matrices (full matrices only assembled on rank 0 later)
    state.kijLocal.assign((size_t)state.localRows * state.numTriangles, ZERO);
    state.distancesLocal.assign((size_t)state.localRows, ZERO);
    if (mpiRank == 0) {
        state.kij.resize(state.numTriangles * state.numTriangles, ZERO);
        state.distances.resize(state.numTriangles, ZERO);
    }
    state.radE.resize(timesteps * state.numTriangles, ZERO);
    state.radB.resize(timesteps * state.numTriangles, ZERO);

    // Set source emission (active for first half of timesteps)
    size_t timeOn = 0;
    size_t timeOff = timesteps / 2;
    for (size_t t = timeOn; t < timeOff; ++t) {
        state.radE[state.idxTN(t, state.sourceIndex)] = 1.0f;
    }
}


// ============================================================================
// GPU (CUDA) Context and Kernels
// Hybrid decomposition:
//   MPI  : contiguous row blocks of triangles across ranks (one GPU per rank)
//   OpenMP: host-side segment generation (exact RNG stream), area/offset init
//   CUDA : form factors (flattened-octree ray tracing), tau/weights,
//          wave-propagation timestep, cross-correlation distances
// ============================================================================

inline void cudaCheck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        exit(1);
    }
}

struct GpuCtx {
    int device = 0;
    int numNodes = 0;
    float* dTri = nullptr;        // N * 12 : a(3) b(3) c(3) normal(3)
    float* dCenter = nullptr;     // N * 3
    float* dNodeGeom = nullptr;   // nodes * 6 : center(3) halfExtent(3)
    int* dNodeChild = nullptr;    // nodes * 8
    int* dNodeTriStart = nullptr; // nodes
    int* dNodeTriCount = nullptr; // nodes
    int* dLeafTris = nullptr;     // concatenated leaf triangle indices
    float* dKij = nullptr;        // localRows * N
    float* dW = nullptr;          // localRows * N : min(kij*area_j, 1)
    int* dTau = nullptr;          // localRows * N
    float* dAreas = nullptr;      // N
    float* dRho = nullptr;        // N
    float* dRadE = nullptr;       // T * N
    float* dRadB = nullptr;       // T * N (replicated, updated per timestep via MPI)
    float* dDist = nullptr;       // localRows
};

// Flatten the host octree into GPU arrays (DFS order, same traversal semantics).
void flattenOctreeRec(const Octree* node,
                      std::vector<float>& geom, std::vector<int>& child,
                      std::vector<int>& triStart, std::vector<int>& triCount,
                      std::vector<int>& leafTris) {
    int my = (int)triCount.size();
    geom.push_back(node->center.x); geom.push_back(node->center.y); geom.push_back(node->center.z);
    geom.push_back(node->halfExtent.x); geom.push_back(node->halfExtent.y); geom.push_back(node->halfExtent.z);
    for (int c = 0; c < 8; ++c) child.push_back(-1);
    triStart.push_back(-1); triCount.push_back(0);
    if (!node->triangleIndices.empty()) {
        triStart[my] = (int)leafTris.size();
        triCount[my] = (int)node->triangleIndices.size();
        for (size_t idx : node->triangleIndices) leafTris.push_back((int)idx);
        return;
    }
    for (int c = 0; c < 8; ++c) {
        if (node->children[c]) {
            int ch = (int)triCount.size();
            flattenOctreeRec(node->children[c].get(), geom, child, triStart, triCount, leafTris);
            child[(size_t)my * 8 + c] = ch;
        }
    }
}

void initGpu(SimulationState& state, GpuCtx& g, int mpiRank, int mpiSize) {
    int ndev = 0;
    cudaCheck(cudaGetDeviceCount(&ndev), "cudaGetDeviceCount");
    g.device = (ndev > 0) ? (mpiRank % ndev) : 0;
    cudaCheck(cudaSetDevice(g.device), "cudaSetDevice");

    size_t N = state.numTriangles;
    size_t T = state.numTimesteps;
    size_t LR = (size_t)state.localRows;

    std::vector<float> triData(N * 12), centers(N * 3);
    for (size_t i = 0; i < N; ++i) {
        const Triangle& t = state.triangles[i];
        float* d = &triData[i * 12];
        d[0]=t.a.x; d[1]=t.a.y; d[2]=t.a.z;
        d[3]=t.b.x; d[4]=t.b.y; d[5]=t.b.z;
        d[6]=t.c.x; d[7]=t.c.y; d[8]=t.c.z;
        Vec3 n = t.normal(); d[9]=n.x; d[10]=n.y; d[11]=n.z;
        Vec3 c = t.center(); centers[i*3]=c.x; centers[i*3+1]=c.y; centers[i*3+2]=c.z;
    }
    std::vector<float> geom; std::vector<int> child, triStart, triCount, leafTris;
    flattenOctreeRec(&state.octree, geom, child, triStart, triCount, leafTris);
    g.numNodes = (int)triCount.size();

    auto allocCopy = [&](void** ptr, size_t bytes, const void* host) {
        cudaCheck(cudaMalloc(ptr, bytes), "cudaMalloc");
        if (host && bytes) cudaCheck(cudaMemcpy(*ptr, host, bytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    };
    allocCopy((void**)&g.dTri, N * 12 * sizeof(float), triData.data());
    allocCopy((void**)&g.dCenter, N * 3 * sizeof(float), centers.data());
    allocCopy((void**)&g.dNodeGeom, geom.size() * sizeof(float), geom.data());
    allocCopy((void**)&g.dNodeChild, child.size() * sizeof(int), child.data());
    allocCopy((void**)&g.dNodeTriStart, triStart.size() * sizeof(int), triStart.data());
    allocCopy((void**)&g.dNodeTriCount, triCount.size() * sizeof(int), triCount.data());
    allocCopy((void**)&g.dLeafTris, leafTris.size() * sizeof(int), leafTris.data());
    allocCopy((void**)&g.dAreas, N * sizeof(float), state.areas.data());
    allocCopy((void**)&g.dRho, N * sizeof(float), state.rho.data());
    allocCopy((void**)&g.dRadE, T * N * sizeof(float), state.radE.data());
    allocCopy((void**)&g.dKij, LR * N * sizeof(float), nullptr);
    allocCopy((void**)&g.dW, LR * N * sizeof(float), nullptr);
    allocCopy((void**)&g.dTau, LR * N * sizeof(int), nullptr);
    allocCopy((void**)&g.dRadB, T * N * sizeof(float), nullptr);
    allocCopy((void**)&g.dDist, LR * sizeof(float), nullptr);
    if (LR * N) cudaCheck(cudaMemset(g.dKij, 0, LR * N * sizeof(float)), "cudaMemset kij");
    if (T * N) cudaCheck(cudaMemset(g.dRadB, 0, T * N * sizeof(float)), "cudaMemset radB");
}

void freeGpu(GpuCtx& g) {
    float* fp[] = {g.dTri,g.dCenter,g.dNodeGeom,g.dKij,g.dW,g.dAreas,g.dRho,g.dRadE,g.dRadB,g.dDist};
    int* ip[] = {g.dNodeChild,g.dNodeTriStart,g.dNodeTriCount,g.dLeafTris,g.dTau};
    for (float* x : fp) if (x) cudaFree(x);
    for (int* x : ip) if (x) cudaFree(x);
}

// ---- Device helpers ----

HD_ALWAYS inline bool rayIntersectsBoxDev(const float* geom, int node, const Vec3& p1, const Vec3& p2) {
    float cx = geom[node*6+0], cy = geom[node*6+1], cz = geom[node*6+2];
    float hx = geom[node*6+3], hy = geom[node*6+4], hz = geom[node*6+5];
    Vec3 d = (p2 - p1) * 0.5f;
    Vec3 c = {p1.x + d.x - cx, p1.y + d.y - cy, p1.z + d.z - cz};
    Vec3 ad = {fabsf(d.x), fabsf(d.y), fabsf(d.z)};
    if (fabsf(c.x) > hx + ad.x) return false;
    if (fabsf(c.y) > hy + ad.y) return false;
    if (fabsf(c.z) > hz + ad.z) return false;
    if (fabsf(d.y * c.z - d.z * c.y) > hy * ad.z + hz * ad.y + EPSILON) return false;
    if (fabsf(d.z * c.x - d.x * c.z) > hz * ad.x + hx * ad.z + EPSILON) return false;
    if (fabsf(d.x * c.y - d.y * c.x) > hx * ad.y + hy * ad.x + EPSILON) return false;
    return true;
}

__device__ bool isRayBlockedDev(const Vec3& from, const Vec3& to,
                                const float* triData, const float* nodeGeom, const int* nodeChild,
                                const int* nodeTriStart, const int* nodeTriCount, const int* leafTris,
                                int srcIdx, int dstIdx) {
    Vec3 dir = to - from;
    val_t rayLen = dir.norm();
    if (rayLen < EPSILON) return true;
    Vec3 dirNorm = dir / rayLen;
    int stack[256];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        int node = stack[--sp];
        int cnt = nodeTriCount[node];
        if (cnt > 0) {
            int start = nodeTriStart[node];
            for (int q = 0; q < cnt; ++q) {
                int idx = leafTris[start + q];
                if (idx == srcIdx || idx == dstIdx) continue;
                const float* t = triData + (size_t)idx * 12;
                Vec3 v0(t[0],t[1],t[2]), v1(t[3],t[4],t[5]), v2(t[6],t[7],t[8]);
                val_t dist = rayTriangleIntersect(from, dirNorm, v0, v1, v2);
                if (dist > EPSILON && dist < rayLen - EPSILON) return true;
            }
        } else {
            for (int c = 7; c >= 0; --c) {
                int ch = nodeChild[node*8 + c];
                if (ch < 0) continue;
                if (!rayIntersectsBoxDev(nodeGeom, ch, from, to)) continue;
                if (sp < 256) stack[sp++] = ch;
            }
        }
    }
    return false;
}

// ---- Form factor kernel: one thread per (i,j) pair in a row chunk ----
__global__ void formFactorKernel(const float* __restrict__ triData,
                                 const float* __restrict__ nodeGeom, const int* __restrict__ nodeChild,
                                 const int* __restrict__ nodeTriStart, const int* __restrict__ nodeTriCount,
                                 const int* __restrict__ leafTris,
                                 const float* __restrict__ rnd, float* __restrict__ kijLocal,
                                 int N, int rowGlobalStart, int chunkRows, int localStart) {
    int flat = blockIdx.x * blockDim.x + threadIdx.x;
    int total = chunkRows * N;
    if (flat >= total) return;
    int j = flat % N;
    int cr = flat / N;
    int i = rowGlobalStart + cr;
    int li = i - localStart;
    float* out = &kijLocal[(size_t)li * N + j];
    if (i == j) { *out = ZERO; return; }
    const float* ti = triData + (size_t)i * 12;
    const float* tj = triData + (size_t)j * 12;
    Vec3 nI(ti[9],ti[10],ti[11]), nJ(tj[9],tj[10],tj[11]);
    if (nI.dot(nJ) > 0.99f) { *out = ZERO; return; }
    Vec3 aI(ti[0],ti[1],ti[2]), bI(ti[3],ti[4],ti[5]), cI(ti[6],ti[7],ti[8]);
    Vec3 aJ(tj[0],tj[1],tj[2]), bJ(tj[3],tj[4],tj[5]), cJ(tj[6],tj[7],tj[8]);
    Vec3 abI = bI - aI, acI = cI - aI;
    Vec3 abJ = bJ - aJ, acJ = cJ - aJ;
    const float* rp = rnd + (size_t)flat * (NUM_RAYS * 4);
    val_t kij = ZERO;
    for (int r = 0; r < NUM_RAYS; ++r) {
        val_t u1 = rp[r*4+0], v1 = rp[r*4+1];
        if (u1 + v1 > 1.0f) { u1 = 1.0f - u1; v1 = 1.0f - v1; }
        val_t u2 = rp[r*4+2], v2 = rp[r*4+3];
        if (u2 + v2 > 1.0f) { u2 = 1.0f - u2; v2 = 1.0f - v2; }
        Vec3 pI = aI + abI * u1 + acI * v1;
        Vec3 pJ = aJ + abJ * u2 + acJ * v2;
        if (isRayBlockedDev(pI, pJ, triData, nodeGeom, nodeChild, nodeTriStart, nodeTriCount, leafTris, i, j)) continue;
        Vec3 v = pJ - pI;
        val_t distSqr = v.squaredNorm();
        if (distSqr < EPSILON) continue;
        val_t vNorm = sqrtf(distSqr);
        val_t cI = v.dot(nI) / vNorm; cI = cI > ZERO ? cI : ZERO;
        val_t cJ = (-v).dot(nJ) / vNorm; cJ = cJ > ZERO ? cJ : ZERO;
        if (cI <= ZERO || cJ <= ZERO) continue;
        kij += (cI * cJ) / (PI * distSqr);
    }
    *out = kij * INV_NUM_RAYS;
}

// ---- Tau + simulation weights kernel ----
__global__ void tauWeightKernel(const float* __restrict__ center, const float* __restrict__ kijLocal,
                                const float* __restrict__ areas, float* __restrict__ wLocal,
                                int* __restrict__ tauLocal, int N, int localStart, int localRows) {
    int flat = blockIdx.x * blockDim.x + threadIdx.x;
    int total = localRows * N;
    if (flat >= total) return;
    int j = flat % N;
    int li = flat / N;
    int i = localStart + li;
    size_t idx = (size_t)li * N + j;
    if (i == j) { tauLocal[idx] = 0; wLocal[idx] = ZERO; return; }
    float dx = center[(size_t)i*3+0] - center[(size_t)j*3+0];
    float dy = center[(size_t)i*3+1] - center[(size_t)j*3+1];
    float dz = center[(size_t)i*3+2] - center[(size_t)j*3+2];
    float dist = sqrtf(dx*dx + dy*dy + dz*dz);
    tauLocal[idx] = (int)ceilf(dist * INV_WAVE_SPEED);
    float w = kijLocal[idx] * areas[j];
    wLocal[idx] = w < ONE ? w : ONE;
}

// ---- One wave-propagation timestep kernel (local rows) ----
__global__ void simStepKernel(const int* __restrict__ tauLocal, const float* __restrict__ wLocal,
                              const float* radB, const float* __restrict__ radE,
                              const float* __restrict__ rho, float* radBout,
                              int N, int T, int t, int localStart, int localRows) {
    int li = blockIdx.x * blockDim.x + threadIdx.x;
    if (li >= localRows) return;
    int i = localStart + li;
    val_t sumB = ZERO;
    const int* tauRow = tauLocal + (size_t)li * N;
    const float* wRow = wLocal + (size_t)li * N;
    for (int j = 0; j < N; ++j) {
        if (j == i) continue;
        int tauij = tauRow[j];
        if (t < tauij) continue;
        float w = wRow[j];
        if (w <= ZERO) continue;
        val_t radJ = radB[(size_t)(t - tauij) * N + j];
        if (radJ <= ZERO) continue;
        sumB += w * radJ;
    }
    radBout[(size_t)t * N + i] = rho[i] * sumB + radE[(size_t)t * N + i];
    (void)T;
}

// ---- Cross-correlation distance kernel (local rows) ----
__global__ void distanceKernel(const float* __restrict__ radB, float* __restrict__ distLocal,
                               int N, int T, int sourceIndex, int localStart, int localRows) {
    int li = blockIdx.x * blockDim.x + threadIdx.x;
    if (li >= localRows) return;
    int i = localStart + li;
    val_t maxCorr = ZERO;
    int bestT = 0;
    for (int t = 0; t < T; ++t) {
        val_t sum = ZERO;
        for (int tt = t; tt < T; ++tt) {
            val_t pB = radB[(size_t)tt * N + i];
            val_t pS = radB[(size_t)(tt - t) * N + sourceIndex];
            sum += pS * pB;
        }
        if (sum > maxCorr) { maxCorr = sum; bestT = t; }
    }
    distLocal[li] = WAVE_SPEED * (val_t)bestT;
}

// ============================================================================
// Precomputation Phase
// ============================================================================

void computeFormFactors(SimulationState& state, GpuCtx& g) {
    const int N = (int)state.numTriangles;
    const int LR = state.localRows;
    const int LS = state.localStart;
    if (LR == 0 || N == 0) return;

    const int TARGET_PAIRS = 16384;
    int chunkRowsMax = std::max(1, TARGET_PAIRS / std::max(1, N));
    size_t chunkFloats = (size_t)chunkRowsMax * (size_t)N * (NUM_RAYS * 4);
    size_t chunkBytes = chunkFloats * sizeof(float);

    int wantThreads = omp_get_max_threads();
    if (wantThreads > 16) wantThreads = 16;
    if (wantThreads < 1) wantThreads = 1;
    if (wantThreads > LR) wantThreads = LR;

    #pragma omp parallel num_threads(wantThreads)
    {
        cudaSetDevice(g.device);
        int tid = omp_get_thread_num();
        int nt = omp_get_num_threads();
        int segStart = LS + (int)((int64_t)LR * tid / nt);
        int segEnd = LS + (int)((int64_t)LR * (tid + 1) / nt);
        if (segEnd > segStart) {
            // Double-buffered pinned/device staging: chunk q+2 reuses slot q only
            // after its H2D copy event fired, so the host never overwrites a
            // pinned buffer the DMA engine is still reading.
            float* pinned[2] = {nullptr, nullptr};
            float* devRnd[2] = {nullptr, nullptr};
            cudaEvent_t copyDone[2] = {nullptr, nullptr};
            cudaStream_t stream = nullptr;
            for (int b = 0; b < 2; ++b) {
                cudaHostAlloc(&pinned[b], chunkBytes, cudaHostAllocDefault);
                cudaMalloc(&devRnd[b], chunkBytes);
                cudaEventCreateWithFlags(&copyDone[b], cudaEventDisableTiming);
            }
            cudaStreamCreate(&stream);

            // Reproduce exact sequential MT19937 stream position for this segment.
            RandomGenerator rng(42);
            rng.discard(state.rowRngOffsets[(size_t)segStart]);

            int chunkIdx = 0;
            for (int cs = segStart; cs < segEnd; ) {
                int slot = chunkIdx & 1;
                if (chunkIdx >= 2) cudaEventSynchronize(copyDone[slot]);
                int rowsHere = std::min(chunkRowsMax, segEnd - cs);
                float* wp = pinned[slot];
                for (int cr = 0; cr < rowsHere; ++cr) {
                    int i = cs + cr;
                    Vec3 ni = state.triangles[(size_t)i].normal();
                    for (int j = 0; j < N; ++j) {
                        if (j == i || ni.dot(state.triangles[(size_t)j].normal()) > 0.99f) {
                            for (int k = 0; k < NUM_RAYS * 4; ++k) *wp++ = ZERO;
                        } else {
                            for (int k = 0; k < NUM_RAYS * 4; ++k) *wp++ = rng.rand();
                        }
                    }
                }
                size_t bytesHere = (size_t)rowsHere * (size_t)N * (NUM_RAYS * 4) * sizeof(float);
                cudaMemcpyAsync(devRnd[slot], pinned[slot], bytesHere, cudaMemcpyHostToDevice, stream);
                cudaEventRecord(copyDone[slot], stream);
                int total = rowsHere * N;
                int blocks = (total + 255) / 256;
                formFactorKernel<<<blocks, 256, 0, stream>>>(
                    g.dTri, g.dNodeGeom, g.dNodeChild, g.dNodeTriStart, g.dNodeTriCount, g.dLeafTris,
                    devRnd[slot], g.dKij, N, cs, rowsHere, LS);
                cs += rowsHere;
                ++chunkIdx;
            }
            cudaCheck(cudaStreamSynchronize(stream), "form factor stream");
            cudaStreamDestroy(stream);
            for (int b = 0; b < 2; ++b) {
                cudaEventDestroy(copyDone[b]);
                cudaFree(devRnd[b]);
                cudaFreeHost(pinned[b]);
            }
        }
    }
}

void computeTimeDelays(SimulationState& state, GpuCtx& g) {
    // Also precomputes simulation weights w_ij = min(kij * area_j, 1) on device.
    const int N = (int)state.numTriangles;
    const int LR = state.localRows;
    if (LR == 0) return;
    int total = LR * N;
    int blocks = (total + 255) / 256;
    tauWeightKernel<<<blocks, 256>>>(g.dCenter, g.dKij, g.dAreas, g.dW, g.dTau, N, state.localStart, LR);
    cudaDeviceSynchronize();
}

// ============================================================================
// Simulation Phase (Wave Propagation)
// ============================================================================

void runSimulation(SimulationState& state, GpuCtx& g, int mpiRank, int mpiSize, MPI_Comm comm) {
    const int N = (int)state.numTriangles;
    const int T = (int)state.numTimesteps;
    const int LR = state.localRows;

    std::vector<int> counts(mpiSize), displs(mpiSize);
    {
        size_t NN = state.numTriangles;
        size_t base = NN / (size_t)mpiSize, rem = NN % (size_t)mpiSize;
        int off = 0;
        for (int r = 0; r < mpiSize; ++r) {
            counts[r] = (int)(base + ((size_t)r < rem ? 1 : 0));
            displs[r] = off;
            off += counts[r];
        }
    }
    std::vector<float> slice((size_t)std::max(1, LR));
    std::vector<float> fullRow((size_t)N);

    for (int t = 0; t < T; ++t) {
        if (LR > 0) {
            int blocks = (LR + 255) / 256;
            simStepKernel<<<blocks, 256>>>(g.dTau, g.dW, g.dRadB, g.dRadE, g.dRho, g.dRadB,
                                           N, T, t, state.localStart, LR);
            cudaMemcpy(slice.data(), g.dRadB + (size_t)t * N + state.localStart,
                       (size_t)LR * sizeof(float), cudaMemcpyDeviceToHost);
        }
        // Replicate the full radB[t,:] row on every rank (needed for delays).
        MPI_Allgatherv(slice.data(), LR, MPI_FLOAT, fullRow.data(), counts.data(), displs.data(),
                       MPI_FLOAT, comm);
        memcpy(&state.radB[(size_t)t * N], fullRow.data(), (size_t)N * sizeof(float));
        cudaMemcpy(g.dRadB + (size_t)t * N, fullRow.data(), (size_t)N * sizeof(float),
                   cudaMemcpyHostToDevice);
        if (mpiRank == 0 && ((t + 1) % 10 == 0 || t + 1 == T)) {
            printf("  Timestep %d/%d\n", t + 1, T);
        }
    }
}

// ============================================================================
// Distance Computation (Cross-Correlation)
// ============================================================================

void computeDistances(SimulationState& state, GpuCtx& g) {
    const int LR = state.localRows;
    if (LR == 0) return;
    int blocks = (LR + 255) / 256;
    distanceKernel<<<blocks, 256>>>(g.dRadB, g.dDist, (int)state.numTriangles,
                                    (int)state.numTimesteps, (int)state.sourceIndex,
                                    state.localStart, LR);
    cudaMemcpy(state.distancesLocal.data(), g.dDist, (size_t)LR * sizeof(float), cudaMemcpyDeviceToHost);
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
    int mpiRank = 0, mpiSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &mpiRank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpiSize);

    int targetTriangles = 320;
    int timesteps = 50;
    int sourceIdx = 0;
    val_t reflectivity = 0.8f;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments (identical on every rank under mpirun)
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
            if (mpiRank == 0) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (mpiRank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    int subdivisions = getSubdivisionsForTriangleCount(targetTriangles);

    if (mpiRank == 0) {
        printf("Room Response Simulation Benchmark\n");
        printf("===================================\n");
        printf("Target triangles: %d (using %d subdivisions)\n", targetTriangles, subdivisions);
        printf("Timesteps: %d\n", timesteps);
        printf("Source triangle: %d\n", sourceIdx);
        printf("Reflectivity: %.2f\n", reflectivity);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("MPI ranks: %d\n", mpiSize);
        printf("\n");
    }

    // Initialize (mesh/octree replicated, work partitioned by rows)
    SimulationState state;
    initializeSimulation(state, subdivisions, static_cast<size_t>(timesteps),
                         static_cast<size_t>(sourceIdx), reflectivity, mpiRank, mpiSize);

    GpuCtx gpu;
    initGpu(state, gpu, mpiRank, mpiSize);

    if (mpiRank == 0) printf("\n");

    // Precomputation (form factors on CUDA; exchanges via MPI as needed)
    auto startPre = std::chrono::high_resolution_clock::now();

    // Per-row MT19937 draw counts: reproduces the exact sequential RNG stream
    // of the original code. Pair (i,j) draws 64 uniforms iff i!=j and the
    // pair is not culled by the normal-dot test (which consumes no draws).
    {
        size_t N = state.numTriangles;
        std::vector<uint64_t> rowDraws(N, 0);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < N; ++i) {
            uint64_t cnt = 0;
            Vec3 ni = state.triangles[i].normal();
            for (size_t j = 0; j < N; ++j) {
                if (i == j) continue;
                if (ni.dot(state.triangles[j].normal()) > 0.99f) continue;
                cnt++;
            }
            rowDraws[i] = cnt * (uint64_t)(NUM_RAYS * 4);
        }
        state.rowRngOffsets.assign(N + 1, 0);
        for (size_t i = 0; i < N; ++i) state.rowRngOffsets[i + 1] = state.rowRngOffsets[i] + rowDraws[i];
    }

    if (mpiRank == 0) printf("Computing form factors (Kij)...\n");
    computeFormFactors(state, gpu);
    computeTimeDelays(state, gpu);
    cudaDeviceSynchronize();

    // Host copy of local kij slice + gather full matrix on rank 0 (validation)
    if (state.localRows > 0) {
        cudaMemcpy(state.kijLocal.data(), gpu.dKij,
                   (size_t)state.localRows * state.numTriangles * sizeof(val_t),
                   cudaMemcpyDeviceToHost);
    }
    {
        size_t N = state.numTriangles;
        std::vector<int> counts(mpiSize), displs(mpiSize);
        size_t base = N / (size_t)mpiSize, rem = N % (size_t)mpiSize;
        int off = 0;
        for (int r = 0; r < mpiSize; ++r) {
            size_t rows = base + ((size_t)r < rem ? 1 : 0);
            counts[r] = (int)(rows * N);
            displs[r] = off;
            off += counts[r];
        }
        MPI_Gatherv(state.kijLocal.data(), state.localRows * (int)N, MPI_FLOAT,
                    mpiRank == 0 ? state.kij.data() : nullptr, counts.data(), displs.data(),
                    MPI_FLOAT, 0, MPI_COMM_WORLD);
    }

    auto endPre = std::chrono::high_resolution_clock::now();
    auto preDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endPre - startPre).count();

    long simDuration = 0, distDuration = 0;
    if (mpiRank == 0) printf("Precomputation time: %ld ms\n", preDuration);

    // Simulation
    {
        auto startSim = std::chrono::high_resolution_clock::now();
        if (mpiRank == 0) printf("Running wave propagation simulation...\n");
        runSimulation(state, gpu, mpiRank, mpiSize, MPI_COMM_WORLD);
        auto endSim = std::chrono::high_resolution_clock::now();
        simDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endSim - startSim).count();
    }
    if (mpiRank == 0) printf("Simulation time: %ld ms\n", simDuration);

    // Distance computation
    {
        auto startDist = std::chrono::high_resolution_clock::now();
        if (mpiRank == 0) printf("Computing distances via cross-correlation...\n");
        computeDistances(state, gpu);
        auto endDist = std::chrono::high_resolution_clock::now();
        distDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endDist - startDist).count();
    }

    // Gather distances on rank 0
    {
        size_t N = state.numTriangles;
        std::vector<int> counts(mpiSize), displs(mpiSize);
        size_t base = N / (size_t)mpiSize, rem = N % (size_t)mpiSize;
        int off = 0;
        for (int r = 0; r < mpiSize; ++r) {
            counts[r] = (int)(base + ((size_t)r < rem ? 1 : 0));
            displs[r] = off;
            off += counts[r];
        }
        MPI_Gatherv(state.distancesLocal.data(), state.localRows, MPI_FLOAT,
                    mpiRank == 0 ? state.distances.data() : nullptr, counts.data(), displs.data(),
                    MPI_FLOAT, 0, MPI_COMM_WORLD);
    }

    long localTotalTime = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::high_resolution_clock::now() - startPre).count();
    long totalTime = 0;
    MPI_Reduce(&localTotalTime, &totalTime, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    int exitCode = 0;

    if (mpiRank == 0) {
        printf("Distance computation time: %ld ms\n", distDuration);
        printf("\n");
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
            if (!validateResults(state)) exitCode = 1;
        }
    }

    freeGpu(gpu);
    MPI_Finalize();
    return exitCode;
}

