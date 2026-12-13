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

#include <mpi.h>

#include "../common/results_output.hpp"

// MPI state: set in main() before any work. The mesh/octree are replicated
// (read-only, modest size); the O(N^2) matrices and O(T*N) state are
// row-partitioned by receiver/triangle index i across ranks.
int mpiRank = 0;
int mpiSize = 1;
inline bool isMainRank() { return mpiRank == 0; }

// Contiguous, balanced row range [begin,end) owned by a rank/triangle count.
inline void rowRange(size_t n, int rank, int size, size_t& begin, size_t& end) {
    const size_t base = n / static_cast<size_t>(size);
    const size_t rem = n % static_cast<size_t>(size);
    const size_t r = static_cast<size_t>(rank);
    begin = r * base + std::min(r, rem);
    end = begin + base + (r < rem ? 1 : 0);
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
    // Advance by n uniform draws (one engine output per draw for float
    // uniform_real_distribution in libstdc++), exactly as if rand() were
    // called n times and the results discarded.
    void discard(uint64_t n) { rng.discard(static_cast<unsigned long long>(n)); }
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

// One sparse simulation entry for a (receiver i, emitter j) pair with
// kij > 0. w == min(kij*area_j, 1) exactly as in the sequential code.
// Entries are stored in increasing j order per row, so the floating-point
// accumulation order in runSimulation() is identical to the original.
struct SimEntry {
    val_t w;
    int tau;
    idx_t j;
};

struct SimulationState {
    size_t numTriangles = 0;
    size_t numTimesteps = 0;

    std::vector<Triangle> triangles;  // replicated (read-only)
    std::vector<val_t> areas;         // replicated
    std::vector<val_t> rho;           // replicated
    // Row-partitioned matrices: only rows [localBegin, localEnd) are stored.
    std::vector<val_t> kijLocal;      // (localN x N, row-major), freed after sparsification
    std::vector<int> tauLocal;        // (localN x N, row-major), freed after sparsification
    std::vector<SimEntry> entries;    // sparse (w,tau,j) for owned rows
    std::vector<size_t> entryOffsets; // localN+1 offsets into entries
    uint64_t localNonZeroKijEps = 0;  // owned kij entries > EPSILON
    // Radiosity transposed as [j][t] (replicated via per-batch allgather).
    // Transposition makes the distance phase access contiguous columns.
    std::vector<val_t> radBByCol;     // (N x T, row-major by triangle)
    std::vector<val_t> distances;     // full on rank 0 after gather; owned slice elsewhere

    Octree octree;                  // Spatial acceleration structure

    size_t sourceIndex = 0;
    size_t localBegin = 0, localEnd = 0;

    size_t localN() const { return localEnd - localBegin; }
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

    if (isMainRank())
        printf("Generated icosphere mesh with %zu triangles\n", state.numTriangles);

    // This rank's receiver row range.
    rowRange(state.numTriangles, mpiRank, mpiSize, state.localBegin, state.localEnd);

    // Build octree for spatial acceleration (replicated, read-only)
    if (isMainRank()) printf("Building octree...\n");
    state.octree.build(state.triangles);

    // Initialize areas
    state.areas.resize(state.numTriangles);
    for (size_t i = 0; i < state.numTriangles; ++i) {
        state.areas[i] = state.triangles[i].area();
    }

    // Initialize reflectivity
    state.rho.resize(state.numTriangles, reflectivity);

    // Row-partitioned matrices: localN x N instead of N x N per rank.
    const size_t ln = state.localN();
    state.kijLocal.assign(ln * state.numTriangles, ZERO);
    state.tauLocal.assign(ln * state.numTriangles, 0);
    state.entryOffsets.assign(ln + 1, 0);
    state.radBByCol.assign(state.numTriangles * timesteps, ZERO);
    state.distances.assign(state.numTriangles, ZERO);
    // Source emission (1.0 for t < timesteps/2 at sourceIndex) is applied
    // inline in runSimulation(), exactly as radE was added there.
}

// ============================================================================
// Precomputation Phase
// ============================================================================

void computeFormFactors(SimulationState& state) {
    if (isMainRank()) printf("Computing form factors (Kij)...\n");
    const size_t N = state.numTriangles;
    RandomGenerator rng(42);

    // Reproduce the sequential RNG stream bit-exactly: the original advances
    // one shared mt19937 in (i,j) lexicographic order, consuming
    // 4 uniforms per ray (2 per random point) x NUM_RAYS per non-culled,
    // off-diagonal pair, and 0 for culled pairs. Jump this rank's engine to
    // the first draw of its owned row block with discard(), whose unit is
    // one engine output per uniform_real_distribution<float> draw (verified
    // for libstdc++). Cost is a single O(offset) skip per rank, negligible
    // beside the O(N^2 * NUM_RAYS) visibility work itself.
    if (state.localBegin > 0) {
        uint64_t draws = 0;
        for (size_t i = 0; i < state.localBegin; ++i) {
            const Vec3 ni = state.triangles[i].normal();
            for (size_t j = 0; j < N; ++j) {
                if (i == j) continue;
                if (ni.dot(state.triangles[j].normal()) > 0.99f) continue; // culled in computeKij
                draws += 4ull * static_cast<uint64_t>(NUM_RAYS);
            }
        }
        rng.discard(draws);
    }

    for (size_t li = 0; li < state.localN(); ++li) {
        const size_t i = state.localBegin + li;
        val_t* row = &state.kijLocal[li * N];
        for (size_t j = 0; j < N; ++j) {
            if (i == j) continue;
            row[j] = computeKij(i, j, state.triangles, state.octree, rng);
        }
    }
    if (isMainRank()) printf("  Progress: %zu/%zu triangles\n", state.numTriangles, state.numTriangles);
}

void computeTimeDelays(SimulationState& state) {
    if (isMainRank()) printf("Computing time delays (Tau)...\n");
    const size_t N = state.numTriangles;
    // Precompute centers once; values identical to Triangle::center().
    std::vector<Vec3> centers(N);
    for (size_t k = 0; k < N; ++k) centers[k] = state.triangles[k].center();

    for (size_t li = 0; li < state.localN(); ++li) {
        const size_t i = state.localBegin + li;
        int* row = &state.tauLocal[li * N];
        for (size_t j = 0; j < N; ++j) {
            if (i == j) continue;
            // Identical arithmetic to computeTau(triangles[i], triangles[j]).
            const val_t dist = (centers[i] - centers[j]).norm();
            row[j] = static_cast<int>(std::ceil(dist * INV_WAVE_SPEED));
        }
    }
}

// ============================================================================
// Simulation Phase (Wave Propagation)
// ============================================================================

// Build sparse per-row entries from the dense local kij/tau rows, applying
// the original per-pair skips (kij<=0) and weight min(kij*area_j,1) once,
// instead of recomputing them at every timestep. Entries keep increasing j,
// preserving the original accumulation order bit-exactly.
void buildSparseEntries(SimulationState& state) {
    const size_t N = state.numTriangles;
    state.entries.clear();
    state.localNonZeroKijEps = 0;
    for (size_t li = 0; li < state.localN(); ++li) {
        state.entryOffsets[li] = state.entries.size();
        const val_t* krow = &state.kijLocal[li * N];
        const int* trow = &state.tauLocal[li * N];
        for (size_t j = 0; j < N; ++j) {
            const val_t kij = krow[j];
            if (kij > EPSILON) ++state.localNonZeroKijEps;
            if (kij <= ZERO) continue;
            state.entries.push_back(SimEntry{std::min(kij * state.areas[j], ONE), trow[j],
                                             static_cast<idx_t>(j)});
        }
    }
    state.entryOffsets[state.localN()] = state.entries.size();
    // Dense rows are no longer needed.
    state.kijLocal.clear(); state.kijLocal.shrink_to_fit();
    state.tauLocal.clear(); state.tauLocal.shrink_to_fit();
}

void runSimulation(SimulationState& state) {
    if (isMainRank()) printf("Running wave propagation simulation...\n");
    const size_t N = state.numTriangles;
    const size_t T = state.numTimesteps;
    const size_t ln = state.localN();
    const size_t timeOff = T / 2;

    buildSparseEntries(state);

    // Global minimum tau (>=1 for distinct centers: ceil of a positive
    // distance). Batches of up to minTau timesteps have no intra-batch
    // dependency, so they can be computed locally and exchanged with a
    // single allgather per batch instead of one per timestep.
    int localMinTau = std::numeric_limits<int>::max();
    for (const auto& e : state.entries) localMinTau = std::min(localMinTau, e.tau);
    int globalMinTau = localMinTau;
    MPI_Allreduce(&localMinTau, &globalMinTau, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    int maxBatch = std::clamp(globalMinTau, 1, 16);
    if (T == 0) maxBatch = 1;

    std::vector<val_t> sendBuf(static_cast<size_t>(maxBatch) * ln);
    std::vector<val_t> recvBuf(static_cast<size_t>(maxBatch) * N);
    std::vector<int> recvCounts(static_cast<size_t>(mpiSize));
    std::vector<int> recvDispls(static_cast<size_t>(mpiSize));
    std::vector<size_t> rankCount(static_cast<size_t>(mpiSize));
    std::vector<size_t> rankOffset(static_cast<size_t>(mpiSize));
    for (int r = 0; r < mpiSize; ++r) {
        size_t b, e;
        rowRange(N, r, mpiSize, b, e);
        rankOffset[static_cast<size_t>(r)] = b;
        rankCount[static_cast<size_t>(r)] = e - b;
    }

    const val_t* rad = state.radBByCol.data();

    for (size_t t0 = 0; t0 < T; t0 += static_cast<size_t>(maxBatch)) {
        const int B = static_cast<int>(std::min(static_cast<size_t>(maxBatch), T - t0));
        for (int b = 0; b < B; ++b) {
            const size_t t = t0 + static_cast<size_t>(b);
            val_t* out = sendBuf.data() + static_cast<size_t>(b) * ln;
            for (size_t li = 0; li < ln; ++li) {
                const size_t i = state.localBegin + li;
                val_t sumB = ZERO;
                const SimEntry* e = state.entries.data() + state.entryOffsets[li];
                const SimEntry* eEnd = state.entries.data() + state.entryOffsets[li + 1];
                for (; e != eEnd; ++e) {
                    if (static_cast<int>(t) < e->tau) continue;
                    const size_t srcTime = t - static_cast<size_t>(e->tau);
                    const val_t radJ = rad[static_cast<size_t>(e->j) * T + srcTime];
                    if (radJ <= ZERO) continue;
                    sumB += e->w * radJ;
                }
                const val_t emission = (i == state.sourceIndex && t < timeOff) ? ONE : ZERO;
                out[li] = state.rho[i] * sumB + emission;
            }
        }
        // Exchange this batch: each rank gets every triangle's radiosity
        // for these timesteps, laid out rank-major then [b][local j].
        int disp = 0;
        for (int r = 0; r < mpiSize; ++r) {
            recvCounts[static_cast<size_t>(r)] =
                static_cast<int>(static_cast<size_t>(B) * rankCount[static_cast<size_t>(r)]);
            recvDispls[static_cast<size_t>(r)] = disp;
            disp += recvCounts[static_cast<size_t>(r)];
        }
        MPI_Allgatherv(sendBuf.data(), B * static_cast<int>(ln), MPI_FLOAT,
                       recvBuf.data(), recvCounts.data(), recvDispls.data(), MPI_FLOAT,
                       MPI_COMM_WORLD);
        // Scatter into transposed [j][t] layout.
        for (int r = 0; r < mpiSize; ++r) {
            const size_t cnt = rankCount[static_cast<size_t>(r)];
            const size_t off = rankOffset[static_cast<size_t>(r)];
            const val_t* block = recvBuf.data() + recvDispls[static_cast<size_t>(r)];
            for (size_t jj = 0; jj < cnt; ++jj) {
                val_t* col = state.radBByCol.data() + (off + jj) * T + t0;
                for (int b = 0; b < B; ++b)
                    col[b] = block[static_cast<size_t>(b) * cnt + jj];
            }
        }
        if (isMainRank() && ((t0 + static_cast<size_t>(B)) % 10 < static_cast<size_t>(B) ||
                             t0 + static_cast<size_t>(B) == T))
            printf("  Timestep %zu/%zu\n", t0 + static_cast<size_t>(B), T);
    }

    // Sparse entries no longer needed (distance phase uses radBByCol).
    state.entries.clear(); state.entries.shrink_to_fit();
    state.entryOffsets.clear(); state.entryOffsets.shrink_to_fit();
}

// ============================================================================
// Distance Computation (Cross-Correlation)
// ============================================================================

void computeDistances(SimulationState& state) {
    if (isMainRank()) printf("Computing distances via cross-correlation...\n");
    const size_t T = state.numTimesteps;

    // Owned triangles only; radBByCol columns are contiguous in t, and the
    // inner accumulation order is identical to the original.
    const val_t* srcCol = state.radBByCol.data() + state.sourceIndex * T;
    for (size_t li = 0; li < state.localN(); ++li) {
        const size_t i = state.localBegin + li;
        const val_t* col = state.radBByCol.data() + i * T;
        val_t maxCorr = ZERO;
        int bestT = 0;

        for (size_t t = 0; t < T; ++t) {
            val_t sum = ZERO;
            for (size_t tt = t; tt < T; ++tt) {
                sum += srcCol[tt - t] * col[tt];
            }
            if (sum > maxCorr) {
                maxCorr = sum;
                bestT = static_cast<int>(t);
            }
        }
        state.distances[i] = WAVE_SPEED * static_cast<val_t>(bestT);
    }

    // Gather the full distance vector on rank 0 (owned slices are contiguous).
    std::vector<int> counts(static_cast<size_t>(mpiSize));
    std::vector<int> displs(static_cast<size_t>(mpiSize));
    for (int r = 0; r < mpiSize; ++r) {
        size_t b, e; rowRange(state.numTriangles, r, mpiSize, b, e);
        counts[static_cast<size_t>(r)] = static_cast<int>(e - b);
        displs[static_cast<size_t>(r)] = static_cast<int>(b);
    }
    MPI_Gatherv(state.distances.data() + state.localBegin, static_cast<int>(state.localN()),
                MPI_FLOAT, state.distances.data(), counts.data(), displs.data(), MPI_FLOAT,
                0, MPI_COMM_WORLD);
}

// ============================================================================
// Validation
// ============================================================================

// Distributed validation: every rank contributes partial statistics via
// reductions; only rank 0 prints. Returns the same verdict on all ranks
// (broadcast), so main() can exit consistently after MPI_Finalize.
bool validateResults(const SimulationState& state) {
    const size_t T = state.numTimesteps;
    val_t localMin = std::numeric_limits<val_t>::max();
    val_t localMax = std::numeric_limits<val_t>::lowest();
    double localSum = 0.0;
    long long localNonZero = 0, localReceived = 0;
    int localNeg = 0, localNonFinite = 0;

    for (size_t li = 0; li < state.localN(); ++li) {
        const size_t i = state.localBegin + li;
        const val_t d = state.distances[i];
        if (d < 0) localNeg = 1;
        if (!std::isfinite(d)) localNonFinite = 1;
        localMin = std::min(localMin, d);
        localMax = std::max(localMax, d);
        localSum += static_cast<double>(d);
        if (d > EPSILON) ++localNonZero;
        const val_t* col = state.radBByCol.data() + i * T;
        for (size_t t = 0; t < T; ++t) {
            if (col[t] > EPSILON) { ++localReceived; break; }
        }
    }
    const long long localKij = static_cast<long long>(state.localNonZeroKijEps);

    val_t minDist, maxDist; double sumDist;
    long long nonZeroCount, receivedEnergy, nonZeroKij;
    int anyNeg, anyNonFinite;
    MPI_Reduce(&localMin, &minDist, 1, MPI_FLOAT, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&localMax, &maxDist, 1, MPI_FLOAT, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&localSum, &sumDist, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&localNonZero, &nonZeroCount, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&localReceived, &receivedEnergy, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&localKij, &nonZeroKij, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&localNeg, &anyNeg, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&localNonFinite, &anyNonFinite, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

    int passed = 1;
    if (isMainRank()) {
        const size_t totalK = state.numTriangles * state.numTriangles;
        printf("\nValidation:\n");
        if (anyNeg) printf("  ERROR: Negative distance found\n");
        if (anyNonFinite) printf("  ERROR: Non-finite distance found\n");
        printf("  Distance range: [%.4f, %.4f]\n", minDist, maxDist);
        printf("  Average distance: %.4f\n", sumDist / static_cast<double>(state.numTriangles));
        printf("  Non-zero distances: %lld/%zu\n", nonZeroCount, state.numTriangles);
        const val_t srcDist = state.distances[state.sourceIndex];
        if (srcDist > WAVE_SPEED * 2) {
            printf("  WARNING: Source triangle distance is non-zero: %.4f\n", srcDist);
        }
        printf("  Triangles receiving energy: %lld/%zu\n", receivedEnergy, state.numTriangles);
        if (receivedEnergy == 0)
            printf("  ERROR: No triangles received energy - simulation failed\n");
        printf("  Non-zero form factors: %lld/%zu (%.2f%%)\n", nonZeroKij, totalK,
               100.0 * static_cast<double>(nonZeroKij) / static_cast<double>(totalK));
        if (nonZeroKij == 0)
            printf("  ERROR: All form factors are zero - visibility computation failed\n");
        passed = (!anyNeg && !anyNonFinite && receivedEnergy > 0 && nonZeroKij > 0) ? 1 : 0;
        if (passed) printf("  Validation: PASSED\n");
    }
    MPI_Bcast(&passed, 1, MPI_INT, 0, MPI_COMM_WORLD);
    return passed != 0;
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
    MPI_Comm_rank(MPI_COMM_WORLD, &mpiRank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpiSize);

    int targetTriangles = 320;
    int timesteps = 50;
    int sourceIdx = 0;
    val_t reflectivity = 0.8f;
    bool validate = false;
    bool printResults = false;
    bool badOption = false;
    bool help = false;

    // Parse command line arguments (identical on every rank)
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
            help = true;
            break;
        } else {
            if (isMainRank()) printf("Unknown option: %s\n", argv[i]);
            badOption = true;
            break;
        }
    }
    if (help) {
        if (isMainRank()) printUsage(argv[0]);
        MPI_Finalize();
        return 0;
    }
    if (badOption) {
        if (isMainRank()) printUsage(argv[0]);
        MPI_Finalize();
        return 1;
    }

    int subdivisions = getSubdivisionsForTriangleCount(targetTriangles);

    if (isMainRank()) {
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

    // Initialize (mesh/octree replicated; matrices row-partitioned)
    SimulationState state;
    initializeSimulation(state, subdivisions, static_cast<size_t>(timesteps),
                         static_cast<size_t>(sourceIdx), reflectivity);
    if (isMainRank()) printf("\n");

    long preDuration = 0, simDuration = 0, distDuration = 0;

    MPI_Barrier(MPI_COMM_WORLD);
    auto startPre = std::chrono::high_resolution_clock::now();
    computeTimeDelays(state);
    computeFormFactors(state);
    MPI_Barrier(MPI_COMM_WORLD);
    auto endPre = std::chrono::high_resolution_clock::now();
    preDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endPre - startPre).count();
    if (isMainRank()) { printf("Precomputation time: %ld ms\n\n", preDuration); }

    MPI_Barrier(MPI_COMM_WORLD);
    auto startSim = std::chrono::high_resolution_clock::now();
    runSimulation(state);
    MPI_Barrier(MPI_COMM_WORLD);
    auto endSim = std::chrono::high_resolution_clock::now();
    simDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endSim - startSim).count();
    if (isMainRank()) { printf("Simulation time: %ld ms\n\n", simDuration); }

    MPI_Barrier(MPI_COMM_WORLD);
    auto startDist = std::chrono::high_resolution_clock::now();
    computeDistances(state);
    MPI_Barrier(MPI_COMM_WORLD);
    auto endDist = std::chrono::high_resolution_clock::now();
    distDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endDist - startDist).count();
    if (isMainRank()) { printf("Distance computation time: %ld ms\n\n", distDuration); }

    long localDurations[3] = {preDuration, simDuration, distDuration};
    long globalDurations[3];
    MPI_Reduce(localDurations, globalDurations, 3, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    int exitCode = 0;
    if (isMainRank()) {
        long totalTime = globalDurations[0] + globalDurations[1] + globalDurations[2];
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
    }

    // Validation is collective (reductions on all ranks, prints on rank 0).
    if (validate) {
        if (!validateResults(state)) exitCode = 1;
    }

    MPI_Finalize();
    return exitCode;
}
