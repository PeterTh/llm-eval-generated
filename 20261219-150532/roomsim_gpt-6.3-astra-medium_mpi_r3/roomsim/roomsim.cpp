/**
 * Room Response Simulation Benchmark
 * 
 * This is a distributed MPI implementation of room impulse response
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
#include <bit>
#include <mpi.h>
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

// Store siblings in parallel arrays so the compiler can test eight boxes
// or triangles at once, without branches for individual candidates.
struct PackedVec {
    val_t x[8]{}, y[8]{}, z[8]{};
    void set(int i, Vec3 v) { x[i] = v.x; y[i] = v.y; z[i] = v.z; }
    Vec3 get(int i) const { return {x[i], y[i], z[i]}; }
};

struct Ray {
    Vec3 origin, direction, midpoint, half, absHalf;
    val_t length;
    idx_t src, dst;
};

struct LeafPacket {
    PackedVec a, edge1, edge2;
    idx_t indices[8]{};
    unsigned active = 0;

    // Möller-Trumbore test, with inactive lanes masked out.
    bool blocked(const Ray& ray) const {
        unsigned hits = 0;
        for (int i = 0; i < 8; ++i) {
            Vec3 e1 = edge1.get(i), e2 = edge2.get(i);
            Vec3 p = ray.direction.cross(e2);
            val_t det = e1.dot(p);
            bool valid = std::abs(det) >= EPSILON;
            val_t inverse = ONE / (valid ? det : ONE);
            Vec3 t = ray.origin - a.get(i);
            Vec3 q = t.cross(e1);
            val_t u = t.dot(p) * inverse;
            val_t v = ray.direction.dot(q) * inverse;
            val_t dist = e2.dot(q) * inverse;
            bool hit = valid & (indices[i] != ray.src) & (indices[i] != ray.dst) &
                       (u >= ZERO) & (u <= ONE) & (v >= ZERO) & (u + v <= ONE) &
                       (dist > EPSILON) & (dist < ray.length - EPSILON);
            hits |= static_cast<unsigned>(hit) << i;
        }
        return (hits & active) != 0;
    }
};

class Octree {
public:
    Vec3 minBound, maxBound;
    Vec3 halfExtent, center;
    std::unique_ptr<Octree> children[8];
    std::vector<LeafPacket> packets;
    PackedVec childCenters, childExtents;
    unsigned childMask = 0;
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
    void makeLeaf(const std::vector<size_t>& indices) {
        packets.resize((indices.size() + 7) / 8);
        for (size_t j = 0; j < indices.size(); ++j) {
            auto& packet = packets[j / 8];
            int i = j % 8;
            const auto& tri = (*allTriangles)[indices[j]];
            packet.active |= 1u << i;
            packet.indices[i] = indices[j];
            packet.a.set(i, tri.a);
            packet.edge1.set(i, tri.b - tri.a);
            packet.edge2.set(i, tri.c - tri.a);
        }
    }

    void buildNode(const std::vector<size_t>& indices, const Vec3& nodeMin, const Vec3& nodeMax) {
        minBound = nodeMin;
        maxBound = nodeMax;
        halfExtent = (maxBound - minBound) * 0.5f;
        center = (minBound + maxBound) * 0.5f;

        // If few enough triangles or too small, make this a leaf
        if (indices.size() <= MAX_OCTREE_TRIS ||
            (maxBound - minBound).norm() < MAX_OCTREE_LEAF_SIZE) {
            makeLeaf(indices);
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
            makeLeaf(indices);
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
                childMask |= 1u << i;
                childCenters.set(i, children[i]->center);
                childExtents.set(i, children[i]->halfExtent);
            }
        }
    }

public:
    bool blocked(const Ray& ray) const {
        if (!childMask) {
            for (const auto& packet : packets)
                if (packet.blocked(ray)) return true;
            return false;
        }
        const Vec3 d = ray.half, ad = ray.absHalf;
        unsigned mask = 0;
        for (int i = 0; i < 8; ++i) {
            Vec3 c = ray.midpoint - childCenters.get(i);
            Vec3 h = childExtents.get(i);
            Vec3 cross = d.cross(c);
            bool hit = (std::abs(c.x) <= h.x + ad.x) &
                       (std::abs(c.y) <= h.y + ad.y) &
                       (std::abs(c.z) <= h.z + ad.z) &
                       (std::abs(cross.x) <= h.y * ad.z + h.z * ad.y + EPSILON) &
                       (std::abs(cross.y) <= h.z * ad.x + h.x * ad.z + EPSILON) &
                       (std::abs(cross.z) <= h.x * ad.y + h.y * ad.x + EPSILON);
            mask |= static_cast<unsigned>(hit) << i;
        }
        for (mask &= childMask; mask; mask &= mask - 1) {
            if (children[std::countr_zero(mask)]->blocked(ray)) return true;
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
    void discard(uint64_t draws) { rng.discard(draws); }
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
// Form Factor Computation (Kij)
// ============================================================================

// Compute form factor Kij between triangle i (receiver) and triangle j (emitter)
val_t computeKij(size_t idxI, size_t idxJ,
                  const std::vector<Triangle>& triangles,
                  const Octree& octree,
                  RandomGenerator& rng) {
    const Triangle& triI = triangles[idxI];
    const Triangle& triJ = triangles[idxJ];

    val_t kij = ZERO;

    for (int r = 0; r < NUM_RAYS; ++r) {
        Vec3 pI = randomPointInTriangle(triI, rng);
        Vec3 pJ = randomPointInTriangle(triJ, rng);

        Vec3 v = pJ - pI;
        val_t distSqr = v.squaredNorm();
        if (distSqr < EPSILON) continue;
        val_t length = std::sqrt(distSqr);
        Vec3 half = v * 0.5f;
        Ray ray{pI, v / length, pI + half, half,
                {std::abs(half.x), std::abs(half.y), std::abs(half.z)},
                length, static_cast<idx_t>(idxI), static_cast<idx_t>(idxJ)};
        if (octree.blocked(ray)) continue;
        val_t cosPhiI = std::max(ZERO, v.dot(triI.normal()) / length);
        val_t cosPhiJ = std::max(ZERO, (-v).dot(triJ.normal()) / length);

        if (cosPhiI <= ZERO || cosPhiJ <= ZERO) continue;

        kij += (cosPhiI * cosPhiJ) / (PI * distSqr);
    }

    return kij * INV_NUM_RAYS;
}

// ============================================================================
// Room Response Simulation State
// ============================================================================

// Contiguous receiver rows keep both the random stream and the output in
// global triangle order. The mesh and visibility tree are read-only replicas.
struct Rows {
    int rank;
    std::vector<int> counts, offsets;

    explicit Rows(int n) {
        int ranks;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &ranks);
        for (int r = 0; r < ranks; ++r) {
            counts.push_back(n / ranks + (r < n % ranks));
            offsets.push_back(r * (n / ranks) + std::min(r, n % ranks));
        }
    }

    int first() const { return offsets[rank]; }
    int size() const { return counts[rank]; }
};

struct SimulationState {
    std::vector<Triangle> triangles;
    size_t numTriangles, numTimesteps, sourceIndex;
    val_t reflectivity;
    Rows rows;
    Octree octree;
    std::vector<val_t> weights; // Kij times emitter area, capped at one
    std::vector<uint8_t> tau;   // Room diameter 20, wave speed 0.5
    std::vector<val_t> history; // Local triangle-major time series
    std::vector<val_t> source;
    std::vector<val_t> distances;
    uint64_t nonZeroKij = 0;
    int minDelay = 41, maxDelay = 0;

    SimulationState(int subdivisions, size_t steps, size_t src, val_t rho)
        : triangles(IcosphereMesh(subdivisions, 10.0f).triangles),
          numTriangles(triangles.size()), numTimesteps(steps),
          sourceIndex(src % numTriangles), reflectivity(rho), rows(numTriangles),
          weights(rows.size() * numTriangles), tau(weights.size()),
          history(rows.size() * steps), source(steps),
          distances(rows.rank == 0 ? numTriangles : 0) {
        if (rows.rank == 0) {
            printf("Generated icosphere mesh with %zu triangles\n", numTriangles);
            printf("Building octree...\n");
        }
        octree.build(triangles);
    }
};

// ============================================================================
// Precomputation
// ============================================================================

void precompute(SimulationState& state) {
    const auto& rows = state.rows;
    const auto& triangles = state.triangles;
    const size_t n = state.numTriangles;
    std::vector<val_t> areas(n);
    std::vector<Vec3> centers(n);
    for (size_t j = 0; j < n; ++j) {
        areas[j] = triangles[j].area();
        centers[j] = triangles[j].center();
    }

    if (rows.rank == 0) printf("Computing time delays (Tau)...\n");
    uint64_t pairs = 0;
    for (int local = 0; local < rows.size(); ++local) {
        size_t i = rows.first() + local;
        for (size_t j = 0; j < n; ++j) {
            // Culled pairs consume no random numbers and contribute no energy.
            if (i == j || triangles[i].normal().dot(triangles[j].normal()) > 0.99f) continue;
            int delay = static_cast<int>(std::ceil((centers[i] - centers[j]).norm() * INV_WAVE_SPEED));
            state.tau[local * n + j] = delay;
            state.minDelay = std::min(state.minDelay, delay);
            state.maxDelay = std::max(state.maxDelay, delay);
            ++pairs;
        }
    }

    // Each ray draws four floats, each using one 32-bit mt19937 result.
    uint64_t preceding = 0;
    MPI_Exscan(&pairs, &preceding, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    RandomGenerator rng(42);
    if (rows.rank != 0 && pairs) rng.discard(preceding * NUM_RAYS * 4);

    if (rows.rank == 0) printf("Computing form factors (Kij)...\n");
    for (int local = 0; local < rows.size(); ++local) {
        for (size_t j = 0; j < n; ++j) {
            size_t k = local * n + j;
            if (!state.tau[k]) continue;
            val_t kij = computeKij(rows.first() + local, j, triangles, state.octree, rng);
            state.nonZeroKij += kij > EPSILON;
            state.weights[k] = std::min(kij * areas[j], ONE);
        }
    }
    int limits[] = {-state.minDelay, state.maxDelay};
    MPI_Allreduce(MPI_IN_PLACE, limits, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    state.minDelay = -limits[0];
    state.maxDelay = limits[1];
    if (rows.rank == 0) printf("  Progress: %zu/%zu triangles\n", n, n);
}

// ============================================================================
// Wave propagation
// ============================================================================

void runSimulation(SimulationState& state) {
    const auto& rows = state.rows;
    const size_t n = state.numTriangles, steps = state.numTimesteps;
    if (rows.rank == 0) printf("Running wave propagation simulation...\n");

    // No receiver needs a value from the current batch. Exchange whole
    // batches to amortize latency, keeping only the reachable past globally.
    const size_t batch = state.minDelay;
    const size_t window = state.maxDelay;
    std::vector<val_t> past(window * n), outgoing(batch * rows.size()), incoming(batch * n);
    std::vector<int> counts(rows.counts.size()), offsets(counts.size());
    std::vector<const val_t*> delayed(window + 1);
    for (size_t start = 0; start < steps; start += batch) {
        size_t length = std::min(batch, steps - start);
        for (size_t b = 0; b < length; ++b) {
            size_t t = start + b;
            for (size_t d = 0; d <= window; ++d)
                delayed[d] = past.data() + ((t + window - d) % window) * n;

            for (int local = 0; local < rows.size(); ++local) {
                val_t sum = ZERO;
                const auto* delay = state.tau.data() + local * n;
                const auto* weight = state.weights.data() + local * n;
                for (size_t j = 0; j < n; ++j) {
                    val_t rad = delayed[delay[j]][j];
                    if (rad > ZERO && weight[j] > ZERO) sum += weight[j] * rad;
                }
                val_t emission = (rows.first() + local == static_cast<int>(state.sourceIndex)
                                  && t < steps / 2) ? ONE : ZERO;
                val_t value = state.reflectivity * sum + emission;
                state.history[local * steps + t] = value;
                outgoing[b * rows.size() + local] = value;
            }
            if (rows.rank == 0 && ((t + 1) % 10 == 0 || t + 1 == steps))
                printf("  Timestep %zu/%zu\n", t + 1, steps);
        }
        if (length == 1) {
            val_t* slice = past.data() + (start % window) * n;
            MPI_Allgatherv(outgoing.data(), rows.size(), MPI_FLOAT, slice,
                           rows.counts.data(), rows.offsets.data(), MPI_FLOAT, MPI_COMM_WORLD);
            state.source[start] = slice[state.sourceIndex];
            continue;
        }
        for (size_t r = 0; r < counts.size(); ++r) {
            counts[r] = rows.counts[r] * length;
            offsets[r] = rows.offsets[r] * length;
        }
        MPI_Allgatherv(outgoing.data(), counts[rows.rank], MPI_FLOAT, incoming.data(),
                       counts.data(), offsets.data(), MPI_FLOAT, MPI_COMM_WORLD);
        for (size_t b = 0; b < length; ++b) {
            val_t* slice = past.data() + ((start + b) % window) * n;
            for (size_t r = 0; r < counts.size(); ++r)
                std::copy_n(incoming.data() + offsets[r] + b * rows.counts[r],
                            rows.counts[r], slice + rows.offsets[r]);
            state.source[start + b] = slice[state.sourceIndex];
        }
    }
}

// ============================================================================
// Distance computation
// ============================================================================

void computeDistances(SimulationState& state) {
    const auto& rows = state.rows;
    if (rows.rank == 0) printf("Computing distances via cross-correlation...\n");
    std::vector<val_t> local(rows.size());
    for (int i = 0; i < rows.size(); ++i) {
        val_t maxCorr = ZERO;
        size_t bestT = 0;
        for (size_t t = 0; t < state.numTimesteps; ++t) {
            val_t sum = ZERO;
            for (size_t tt = t; tt < state.numTimesteps; ++tt)
                sum += state.source[tt - t] * state.history[i * state.numTimesteps + tt];
            if (sum > maxCorr) {
                maxCorr = sum;
                bestT = t;
            }
        }
        local[i] = WAVE_SPEED * static_cast<val_t>(bestT);
    }
    MPI_Gatherv(local.data(), rows.size(), MPI_FLOAT, state.distances.data(),
                rows.counts.data(), rows.offsets.data(), MPI_FLOAT, 0, MPI_COMM_WORLD);
}

// ============================================================================
// Validation
// ============================================================================

bool validateResults(const SimulationState& state, uint64_t receivedEnergy, uint64_t nonZeroKij) {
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
    printf("  Triangles receiving energy: %" PRIu64 "/%zu\n", receivedEnergy, state.numTriangles);

    if (receivedEnergy == 0) {
        printf("  ERROR: No triangles received energy - simulation failed\n");
        return false;
    }

    // Check Kij matrix (should have some non-zero entries)
    printf("  Non-zero form factors: %" PRIu64 "/%zu (%.2f%%)\n",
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
        uint32_t bits = std::bit_cast<uint32_t>(state.distances[i]);
        hash ^= (static_cast<uint64_t>(bits) + i) * 0x9e3779b97f4a7c15ULL;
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

int benchmark(int argc, char** argv, int rank) {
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
            return 0;
        } else {
            if (rank == 0) printf("Unknown option: %s\n", argv[i]);
            if (rank == 0) printUsage(argv[0]);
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

    SimulationState state(subdivisions, timesteps, sourceIdx, reflectivity);
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    precompute(state);
    double preEnd = MPI_Wtime();
    runSimulation(state);
    double simEnd = MPI_Wtime();
    computeDistances(state);
    double distEnd = MPI_Wtime();
    double localElapsed = distEnd - start;
    double maxElapsed = 0.0;
    MPI_Reduce(&localElapsed, &maxElapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    uint64_t totals[2] = {};
    if (validate) {
        uint64_t local[] = {0, state.nonZeroKij};
        for (int i = 0; i < state.rows.size(); ++i) {
            for (size_t t = 0; t < state.numTimesteps; ++t) {
                if (state.history[i * state.numTimesteps + t] > EPSILON) {
                    ++local[0];
                    break;
                }
            }
        }
        MPI_Reduce(local, totals, 2, MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD);
    }
    if (rank != 0) return 0;

    long preDuration = static_cast<long>((preEnd - start) * 1000);
    long simDuration = static_cast<long>((simEnd - preEnd) * 1000);
    long distDuration = static_cast<long>((distEnd - simEnd) * 1000);
    printf("Precomputation time: %ld ms\n", preDuration);
    printf("Simulation time: %ld ms\n", simDuration);
    printf("Distance computation time: %ld ms\n", distDuration);

    // Total time
    long totalTime = static_cast<long>(maxElapsed * 1000);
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

    // Rank zero owns a largest block. Include the propagation buffers in
    // the peak matrix storage estimate, excluding mesh and octree storage.
    size_t memKij = state.weights.size() * sizeof(val_t);
    size_t memTau = state.tau.size() * sizeof(uint8_t);
    size_t memRad = (state.history.size() + t + state.maxDelay * n +
                     state.minDelay * (n + state.rows.size())) * sizeof(val_t);
    size_t totalMem = memKij + memTau + memRad;
    printf("  Memory usage: %.2f MB\n", totalMem / (1024.0 * 1024.0));

    // Hash
    uint64_t hash = computeHash(state);
    printf("  Result hash: %016" PRIX64 "\n", hash);
    printf("\n");
    
    // Print results for external validation
    if (printResults) {
        // Convert distances to double for output
        std::vector<double> distData(state.distances.begin(), state.distances.end());
        print_results(distData, "Distances");
    }

    // Validation
    if (validate) {
        if (!validateResults(state, totals[0], totals[1])) {
            return 1;
        }
    }

    return 0;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int result = benchmark(argc, argv, rank);
    MPI_Bcast(&result, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return result;
}
