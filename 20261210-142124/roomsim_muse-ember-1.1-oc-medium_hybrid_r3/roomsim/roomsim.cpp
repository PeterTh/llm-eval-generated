/**
 * Room Response Simulation Benchmark -- hybrid MPI + OpenMP + CUDA version.
 *
 * Parallelization strategy (used unconditionally):
 *  - MPI: rows i of the N x N form-factor / time-delay matrices and of the
 *    radiosity matrices are partitioned contiguously over ranks (one rank
 *    per GPU per node).  After each timestep the new radiosity row slice is
 *    MPI_Allgatherv'd so every rank can advance time locally; distances are
 *    Allgatherv'd to all ranks at the end.
 *  - CUDA: one GPU per MPI rank computes, for its rows, the time delays
 *    (Tau), the form factors (Kij, octree-accelerated visibility), the wave
 *    propagation step at each timestep, and the cross-correlation distances.
 *  - OpenMP: a fraction of the form-factor rows is computed concurrently on
 *    the host CPUs (all threads of the rank, original octree code path)
 *    while the GPU kernel for the remaining rows runs asynchronously.
 *    OpenMP also parallelizes octree construction (tasks), area/center
 *    extraction and validation scans.
 *
 * The stochastic form-factor sampling uses a per-pair splitmix64 stream
 * seeded deterministically from (i, j), so a pair produces exactly the same
 * random points on host and on device regardless of which computes it.
 * Simulation and distance kernels preserve the original per-row summation
 * order, hence equivalent semantics to the sequential code.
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

// MPI globals
static int g_mpiRank = 0;
static int g_mpiSize = 1;
static bool g_isRoot = true;

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _err = (call);                                              \
        if (_err != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error %s at %s:%d (rank %d)\n",          \
                         cudaGetErrorString(_err), __FILE__, __LINE__, g_mpiRank); \
            std::fflush(stderr);                                                \
            MPI_Abort(MPI_COMM_WORLD, 1);                                       \
        }                                                                       \
    } while (0)

// Contiguous balanced partition of [0, n) over size parts; returns {begin,end}.
static inline std::pair<size_t, size_t> rowRange(size_t n, int rank, int size) {
    size_t base = n / static_cast<size_t>(size);
    size_t rem = n % static_cast<size_t>(size);
    size_t begin = static_cast<size_t>(rank) * base + std::min<size_t>(static_cast<size_t>(rank), rem);
    size_t end = begin + base + (static_cast<size_t>(rank) < rem ? 1 : 0);
    return {begin, end};
}

// ============================================================================
// Deterministic per-pair RNG (splitmix64), identical on host and device
// ============================================================================

__host__ __device__ static inline uint64_t rngNext(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__host__ __device__ static inline uint64_t pairSeed(uint64_t i, uint64_t j) {
    uint64_t h = 42ULL ^ (i + 1) * 0x9e3779b97f4a7c15ULL ^ (j + 1) * 0xbf58476d1ce4e5b9ULL;
    uint64_t z = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__host__ __device__ static inline float rngUniform01(uint64_t& s) {
    // Top 24 bits -> uniform in [0,1), mirroring canonical float generation.
    return static_cast<float>(rngNext(s) >> 40) * (1.0f / 16777216.0f);
}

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
// Octree for Spatial Acceleration (host; built in parallel with OpenMP tasks)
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

        // Parallel tree construction: the root runs as a single task and
        // large subtrees are spawned as OpenMP tasks in buildNode.
        #pragma omp parallel
        {
            #pragma omp single
            buildNode(allIndices, minBound, maxBound);
        }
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

        // Build children; spawn tasks for large subtrees.
        if (indices.size() > 512) {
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
                    #pragma omp task firstprivate(i, childMin, childMax) shared(childIndices)
                    {
                        children[i] = std::make_unique<Octree>();
                        children[i]->allTriangles = allTriangles;
                        children[i]->buildNode(childIndices[i], childMin, childMax);
                    }
                }
            }
            #pragma omp taskwait
        } else {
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

        // Free temporary index storage of internal nodes (already only in
        // childIndices local vectors; triangleIndices stays empty).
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

    template<typename Func>
    bool applyToTris(const Vec3& p1, const Vec3& p2, Func&& func) const {
        if (!triangleIndices.empty()) {
            for (size_t idx : triangleIndices) {
                if (func(idx, (*allTriangles)[idx])) return true;
            }
            return false;
        }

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
// Ray-Triangle Intersection (host, Möller-Trumbore)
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

// ============================================================================
// Host (OpenMP) form-factor computation for one pair
// ============================================================================

val_t cosPhi(const Vec3& v, const Vec3& normal) {
    val_t vNorm = v.norm();
    if (vNorm <= EPSILON) return ZERO;
    return std::max(ZERO, v.dot(normal) / vNorm);
}

inline Vec3 randomPointInTriangle(const Triangle& t, uint64_t& rngState) {
    val_t u = rngUniform01(rngState);
    val_t v = rngUniform01(rngState);
    if (u + v > 1.0f) {
        u = 1.0f - u;
        v = 1.0f - v;
    }
    Vec3 ab = t.b - t.a;
    Vec3 ac = t.c - t.a;
    return t.a + ab * u + ac * v;
}

val_t computeKijHost(size_t idxI, size_t idxJ,
                     const std::vector<Triangle>& triangles,
                     const Octree& octree) {
    const Triangle& triI = triangles[idxI];
    const Triangle& triJ = triangles[idxJ];

    if (triI.normal().dot(triJ.normal()) > 0.99f) return ZERO;

    uint64_t rngState = pairSeed(idxI, idxJ);
    val_t kij = ZERO;

    for (int r = 0; r < NUM_RAYS; ++r) {
        Vec3 pI = randomPointInTriangle(triI, rngState);
        Vec3 pJ = randomPointInTriangle(triJ, rngState);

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
// Device data structures and CUDA kernels
// ============================================================================

struct DevTri {
    float v[9];   // a.xyz b.xyz c.xyz
    float n[3];   // normal
    float c[3];   // center
};

struct GpuNode {
    float center[3];
    float half[3];
    int child[8];
    int triStart;
    int triCount;
};

__device__ __forceinline__ float rayTriDev(float ox, float oy, float oz,
                                           float dx, float dy, float dz,
                                           const float* v) {
    const float e1x = v[3] - v[0], e1y = v[4] - v[1], e1z = v[5] - v[2];
    const float e2x = v[6] - v[0], e2y = v[7] - v[1], e2z = v[8] - v[2];
    const float px = dy * e2z - dz * e2y;
    const float py = dz * e2x - dx * e2z;
    const float pz = dx * e2y - dy * e2x;
    const float det = e1x * px + e1y * py + e1z * pz;
    if (fabsf(det) < 1e-6f) return 3.4028235e38f;
    const float invDet = 1.0f / det;
    const float tx = ox - v[0], ty = oy - v[1], tz = oz - v[2];
    const float u = (tx * px + ty * py + tz * pz) * invDet;
    if (u < 0.0f || u > 1.0f) return 3.4028235e38f;
    const float qx = ty * e1z - tz * e1y;
    const float qy = tz * e1x - tx * e1z;
    const float qz = tx * e1y - ty * e1x;
    const float vv = (dx * qx + dy * qy + dz * qz) * invDet;
    if (vv < 0.0f || u + vv > 1.0f) return 3.4028235e38f;
    return (e2x * qx + e2y * qy + e2z * qz) * invDet;
}

__device__ __forceinline__ bool segHitsBoxDev(float x1, float y1, float z1,
                                              float x2, float y2, float z2,
                                              const GpuNode& nd) {
    const float dx = (x2 - x1) * 0.5f;
    const float dy = (y2 - y1) * 0.5f;
    const float dz = (z2 - z1) * 0.5f;
    const float cx = x1 + dx - nd.center[0];
    const float cy = y1 + dy - nd.center[1];
    const float cz = z1 + dz - nd.center[2];
    const float adx = fabsf(dx), ady = fabsf(dy), adz = fabsf(dz);
    const float hx = nd.half[0], hy = nd.half[1], hz = nd.half[2];
    if (fabsf(cx) > hx + adx) return false;
    if (fabsf(cy) > hy + ady) return false;
    if (fabsf(cz) > hz + adz) return false;
    if (fabsf(dy * cz - dz * cy) > hy * adz + hz * ady + 1e-6f) return false;
    if (fabsf(dz * cx - dx * cz) > hz * adx + hx * adz + 1e-6f) return false;
    if (fabsf(dx * cy - dy * cx) > hx * ady + hy * adx + 1e-6f) return false;
    return true;
}

__device__ __forceinline__ bool rayBlockedDev(float px, float py, float pz,
                                              float qx, float qy, float qz,
                                              const GpuNode* __restrict__ nodes,
                                              const int* __restrict__ triIdx,
                                              const DevTri* __restrict__ tris,
                                              int srcIdx, int dstIdx) {
    float dx = qx - px, dy = qy - py, dz = qz - pz;
    const float rayLen = sqrtf(dx * dx + dy * dy + dz * dz);
    if (rayLen < 1e-6f) return true;
    const float inv = 1.0f / rayLen;
    dx *= inv; dy *= inv; dz *= inv;

    int stack[256];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        const GpuNode& nd = nodes[stack[--sp]];
        if (nd.triCount > 0) {
            for (int k = 0; k < nd.triCount; ++k) {
                const int ti = triIdx[nd.triStart + k];
                if (ti == srcIdx || ti == dstIdx) continue;
                const float dist = rayTriDev(px, py, pz, dx, dy, dz, tris[ti].v);
                if (dist > 1e-6f && dist < rayLen - 1e-6f) return true;
            }
        } else {
            for (int c = 0; c < 8; ++c) {
                const int ch = nd.child[c];
                if (ch >= 0 && segHitsBoxDev(px, py, pz, qx, qy, qz, nodes[ch])) {
                    if (sp < 256) stack[sp++] = ch;
                }
            }
        }
    }
    return false;
}

__device__ __forceinline__ float cosPhiDev(float vx, float vy, float vz,
                                           float nx, float ny, float nz) {
    const float vn = sqrtf(vx * vx + vy * vy + vz * vz);
    if (vn <= 1e-6f) return 0.0f;
    const float d = (vx * nx + vy * ny + vz * nz) / vn;
    return d > 0.0f ? d : 0.0f;
}

// One thread per (row, col) pair.  gridDim.x tiles columns, gridIdx.y = local row.
__global__ void __launch_bounds__(256)
kijKernel(const DevTri* __restrict__ tris,
          const GpuNode* __restrict__ nodes,
          const int* __restrict__ triIdxFlat,
          float* __restrict__ kijLocal,
          int numTris, int rowBeginGlobal, int localRowOffset)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int localRow = blockIdx.y;
    if (j >= numTris) return;
    const int i = rowBeginGlobal + localRow;
    float* out = &kijLocal[(localRowOffset + localRow) * numTris + j];
    if (i == j) { *out = 0.0f; return; }

    const DevTri& triI = tris[i];
    const DevTri& triJ = tris[j];
    if (triI.n[0] * triJ.n[0] + triI.n[1] * triJ.n[1] + triI.n[2] * triJ.n[2] > 0.99f) {
        *out = 0.0f;
        return;
    }

    uint64_t rng = pairSeed((uint64_t)i, (uint64_t)j);
    float kij = 0.0f;
    const float* aI = triI.v; const float* aJ = triJ.v;

    for (int r = 0; r < 16; ++r) {
        float uI = rngUniform01(rng), vI = rngUniform01(rng);
        if (uI + vI > 1.0f) { uI = 1.0f - uI; vI = 1.0f - vI; }
        const float pIx = aI[0] + (aI[3] - aI[0]) * uI + (aI[6] - aI[0]) * vI;
        const float pIy = aI[1] + (aI[4] - aI[1]) * uI + (aI[7] - aI[1]) * vI;
        const float pIz = aI[2] + (aI[5] - aI[2]) * uI + (aI[8] - aI[2]) * vI;

        float uJ = rngUniform01(rng), vJ = rngUniform01(rng);
        if (uJ + vJ > 1.0f) { uJ = 1.0f - uJ; vJ = 1.0f - vJ; }
        const float pJx = aJ[0] + (aJ[3] - aJ[0]) * uJ + (aJ[6] - aJ[0]) * vJ;
        const float pJy = aJ[1] + (aJ[4] - aJ[1]) * uJ + (aJ[7] - aJ[1]) * vJ;
        const float pJz = aJ[2] + (aJ[5] - aJ[2]) * uJ + (aJ[8] - aJ[2]) * vJ;

        if (rayBlockedDev(pIx, pIy, pIz, pJx, pJy, pJz, nodes, triIdxFlat, tris, i, j)) continue;

        const float vx = pJx - pIx, vy = pJy - pIy, vz = pJz - pIz;
        const float distSqr = vx * vx + vy * vy + vz * vz;
        if (distSqr < 1e-6f) continue;

        const float cosI = cosPhiDev(vx, vy, vz, triI.n[0], triI.n[1], triI.n[2]);
        const float cosJ = cosPhiDev(-vx, -vy, -vz, triJ.n[0], triJ.n[1], triJ.n[2]);
        if (cosI <= 0.0f || cosJ <= 0.0f) continue;

        kij += (cosI * cosJ) / (3.14159265358979323846f * distSqr);
    }
    *out = kij * (1.0f / 16.0f);
}

__global__ void __launch_bounds__(256)
tauKernel(const DevTri* __restrict__ tris,
          int* __restrict__ tauLocal,
          int numTris, int rowBeginGlobal)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int localRow = blockIdx.y;
    if (j >= numTris) return;
    const int i = rowBeginGlobal + localRow;
    int* out = &tauLocal[localRow * numTris + j];
    if (i == j) { *out = 0; return; }
    const float dx = tris[i].c[0] - tris[j].c[0];
    const float dy = tris[i].c[1] - tris[j].c[1];
    const float dz = tris[i].c[2] - tris[j].c[2];
    const float dist = sqrtf(dx * dx + dy * dy + dz * dz);
    *out = (int)ceilf(dist * 2.0f);  // INV_WAVE_SPEED == 2
}

// One thread per local row; j-loop order identical to the sequential code.
__global__ void __launch_bounds__(256)
simKernel(const float* __restrict__ kijLocal,
          const int* __restrict__ tauLocal,
          const float* __restrict__ areas,
          float* __restrict__ radB,
          float rho, int sourceIndex, int t, int sourceOnTime,
          int numTris, int numLocalRows, int rowBeginGlobal)
{
    const int li = blockIdx.x * blockDim.x + threadIdx.x;
    if (li >= numLocalRows) return;
    const int i = rowBeginGlobal + li;
    const float* kijRow = &kijLocal[li * numTris];
    const int* tauRow = &tauLocal[li * numTris];

    float sumB = 0.0f;
    for (int j = 0; j < numTris; ++j) {
        if (j == i) continue;
        const int tauij = tauRow[j];
        if (t < tauij) continue;
        const float kij = kijRow[j];
        if (kij <= 0.0f) continue;
        const int srcTime = t - tauij;
        const float radJ = radB[srcTime * numTris + j];
        if (radJ <= 0.0f) continue;
        float w = kij * areas[j];
        if (w > 1.0f) w = 1.0f;
        sumB += w * radJ;
    }
    float emission = 0.0f;
    if (i == sourceIndex && t < sourceOnTime) emission = 1.0f;
    radB[t * numTris + i] = rho * sumB + emission;
}

// One thread per local row; t/tt loops identical to the sequential code.
__global__ void __launch_bounds__(256)
distKernel(const float* __restrict__ radB,
           float* __restrict__ distLocal,
           int sourceIndex, int numTimesteps, int numTris,
           int numLocalRows, int rowBeginGlobal)
{
    const int li = blockIdx.x * blockDim.x + threadIdx.x;
    if (li >= numLocalRows) return;
    const int i = rowBeginGlobal + li;

    float maxCorr = 0.0f;
    int bestT = 0;
    for (int t = 0; t < numTimesteps; ++t) {
        float sum = 0.0f;
        for (int tt = t; tt < numTimesteps; ++tt) {
            const float pB = radB[tt * numTris + i];
            const float pS = radB[(tt - t) * numTris + sourceIndex];
            sum += pS * pB;
        }
        if (sum > maxCorr) {
            maxCorr = sum;
            bestT = t;
        }
    }
    distLocal[li] = 0.5f * (float)bestT;  // WAVE_SPEED == 0.5
}

// ============================================================================
// Flatten host octree for the GPU
// ============================================================================

static void flattenOctreeRec(const Octree& node, std::vector<GpuNode>& nodes,
                             std::vector<int>& triFlat) {
    const int myIdx = static_cast<int>(nodes.size());
    GpuNode gn;
    gn.center[0] = node.center.x; gn.center[1] = node.center.y; gn.center[2] = node.center.z;
    gn.half[0] = node.halfExtent.x; gn.half[1] = node.halfExtent.y; gn.half[2] = node.halfExtent.z;
    for (int c = 0; c < 8; ++c) gn.child[c] = -1;
    gn.triStart = static_cast<int>(triFlat.size());
    gn.triCount = 0;
    nodes.push_back(gn);

    if (!node.triangleIndices.empty()) {
        GpuNode& ref = nodes[myIdx];
        ref.triStart = static_cast<int>(triFlat.size());
        ref.triCount = static_cast<int>(node.triangleIndices.size());
        for (size_t t : node.triangleIndices) triFlat.push_back(static_cast<int>(t));
        return;
    }
    for (int c = 0; c < 8; ++c) {
        if (node.children[c]) {
            const int childIdx = static_cast<int>(nodes.size());
            nodes[myIdx].child[c] = childIdx;
            flattenOctreeRec(*node.children[c], nodes, triFlat);
        }
    }
}

// ============================================================================
// Simulation state (rows partitioned over MPI ranks)
// ============================================================================

struct SimulationState {
    size_t numTriangles = 0;
    size_t numTimesteps = 0;

    std::vector<Triangle> triangles;      // full mesh (replicated)
    std::vector<val_t> areas;             // full, length N
    std::vector<val_t> rho;               // full, length N (uniform value)
    std::vector<val_t> kijLocal;          // local rows x N, row-major
    std::vector<val_t> radB;              // full T x N (assembled via Allgather)
    std::vector<val_t> distances;         // full, length N (after Allgather)

    Octree octree;

    size_t sourceIndex = 0;
    size_t rowBegin = 0;                  // first local row (global index)
    size_t numLocalRows = 0;

    size_t idxLocal(size_t li, size_t j) const { return li * numTriangles + j; }
    size_t idxTN(size_t t, size_t n) const { return t * numTriangles + n; }
};

struct DeviceBuffers {
    DevTri* tris = nullptr;
    GpuNode* nodes = nullptr;
    int* triIdxFlat = nullptr;
    int* tauLocal = nullptr;
    float* kijLocal = nullptr;
    float* radB = nullptr;
    float* areas = nullptr;
    float* distLocal = nullptr;
    size_t numNodes = 0;
};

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

    auto [rb, re] = rowRange(state.numTriangles, g_mpiRank, g_mpiSize);
    state.rowBegin = rb;
    state.numLocalRows = re - rb;

    if (g_isRoot) printf("Generated icosphere mesh with %zu triangles\n", state.numTriangles);

    if (g_isRoot) printf("Building octree...\n");
    state.octree.build(state.triangles);

    state.areas.resize(state.numTriangles);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < state.numTriangles; ++i) {
        state.areas[i] = state.triangles[i].area();
    }

    state.rho.assign(state.numTriangles, reflectivity);
    state.kijLocal.assign(state.numLocalRows * state.numTriangles, ZERO);
    state.radB.assign(timesteps * state.numTriangles, ZERO);
    state.distances.assign(state.numTriangles, ZERO);
}

// ============================================================================
// Device setup / upload
// ============================================================================

DeviceBuffers setupDevice(const SimulationState& state) {
    DeviceBuffers dev;
    const size_t N = state.numTriangles;
    const size_t T = state.numTimesteps;

    // Host staging for triangles.
    std::vector<DevTri> hostTris(N);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; ++i) {
        const Triangle& tr = state.triangles[i];
        DevTri& d = hostTris[i];
        d.v[0] = tr.a.x; d.v[1] = tr.a.y; d.v[2] = tr.a.z;
        d.v[3] = tr.b.x; d.v[4] = tr.b.y; d.v[5] = tr.b.z;
        d.v[6] = tr.c.x; d.v[7] = tr.c.y; d.v[8] = tr.c.z;
        Vec3 nrm = tr.normal();
        d.n[0] = nrm.x; d.n[1] = nrm.y; d.n[2] = nrm.z;
        Vec3 cen = tr.center();
        d.c[0] = cen.x; d.c[1] = cen.y; d.c[2] = cen.z;
    }

    // Flatten octree.
    std::vector<GpuNode> nodes;
    std::vector<int> triFlat;
    nodes.reserve(N * 2);
    triFlat.reserve(N * 2);
    flattenOctreeRec(state.octree, nodes, triFlat);
    dev.numNodes = nodes.size();

    CUDA_CHECK(cudaMalloc(&dev.tris, N * sizeof(DevTri)));
    CUDA_CHECK(cudaMemcpy(dev.tris, hostTris.data(), N * sizeof(DevTri), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMalloc(&dev.nodes, dev.numNodes * sizeof(GpuNode)));
    CUDA_CHECK(cudaMemcpy(dev.nodes, nodes.data(), dev.numNodes * sizeof(GpuNode), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMalloc(&dev.triIdxFlat, std::max<size_t>(triFlat.size(), 1) * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(dev.triIdxFlat, triFlat.data(), triFlat.size() * sizeof(int), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMalloc(&dev.areas, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dev.areas, state.areas.data(), N * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMalloc(&dev.tauLocal, std::max<size_t>(state.numLocalRows * N, 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dev.kijLocal, std::max<size_t>(state.numLocalRows * N, 1) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dev.radB, std::max<size_t>(T * N, 1) * sizeof(float)));
    CUDA_CHECK(cudaMemset(dev.radB, 0, T * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dev.distLocal, std::max<size_t>(state.numLocalRows, 1) * sizeof(float)));
    return dev;
}

void freeDevice(DeviceBuffers& dev) {
    cudaFree(dev.tris);
    cudaFree(dev.nodes);
    cudaFree(dev.triIdxFlat);
    cudaFree(dev.tauLocal);
    cudaFree(dev.kijLocal);
    cudaFree(dev.radB);
    cudaFree(dev.areas);
    cudaFree(dev.distLocal);
}

// ============================================================================
// Precomputation: Tau (CUDA) and Kij (CUDA + concurrent OpenMP host rows)
// ============================================================================

void computePrecomputation(SimulationState& state, DeviceBuffers& dev) {
    const int N = static_cast<int>(state.numTriangles);
    const int localRows = static_cast<int>(state.numLocalRows);
    if (localRows == 0) return;

    if (g_isRoot) printf("Computing time delays (Tau)...\n");
    {
        dim3 block(256);
        dim3 grid((N + block.x - 1) / block.x, localRows);
        tauKernel<<<grid, block>>>(dev.tris, dev.tauLocal, N, (int)state.rowBegin);
        CUDA_CHECK(cudaGetLastError());
    }

    if (g_isRoot) printf("Computing form factors (Kij)...\n");

    // Split local rows: OpenMP host threads compute a fraction concurrently
    // with the asynchronous GPU kernel.  Both paths use pairSeed(i,j), so the
    // sampled rays (and hence the result map) are identical either way.
    const int maxThreads = omp_get_max_threads();
    double cpuFrac = 0.0;
    if (maxThreads >= 4 && localRows >= 8) {
        // Small slice only: measured host octree throughput per rank is far
        // below one GPU, so a large CPU slice would become the bottleneck.
        cpuFrac = std::min(0.05, static_cast<double>(maxThreads) /
                                     static_cast<double>(maxThreads + 256));
    }
    const int cpuRows = static_cast<int>(localRows * cpuFrac);
    const int gpuRows = localRows - cpuRows;

    if (gpuRows > 0) {
        dim3 block(256);
        dim3 grid((N + block.x - 1) / block.x, gpuRows);
        kijKernel<<<grid, block>>>(dev.tris, dev.nodes, dev.triIdxFlat,
                                    dev.kijLocal, N, (int)state.rowBegin, 0);
        CUDA_CHECK(cudaGetLastError());
    }

    // Host/OpenMP rows run while the GPU kernel above is in flight.
    #pragma omp parallel for schedule(static)
    for (int lr = gpuRows; lr < localRows; ++lr) {
        const size_t i = state.rowBegin + static_cast<size_t>(lr);
        val_t* rowPtr = &state.kijLocal[state.idxLocal((size_t)lr, 0)];
        for (size_t j = 0; j < state.numTriangles; ++j) {
            if (i == j) { rowPtr[j] = ZERO; continue; }
            rowPtr[j] = computeKijHost(i, j, state.triangles, state.octree);
        }
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    // Bring GPU rows to the host copy and push host rows to the device copy,
    // so both copies of the local Kij block are complete.
    if (gpuRows > 0) {
        CUDA_CHECK(cudaMemcpy(state.kijLocal.data(),
                              dev.kijLocal,
                              (size_t)gpuRows * N * sizeof(float),
                              cudaMemcpyDeviceToHost));
    }
    if (cpuRows > 0) {
        CUDA_CHECK(cudaMemcpy(dev.kijLocal + (size_t)gpuRows * N,
                              state.kijLocal.data() + (size_t)gpuRows * N,
                              (size_t)cpuRows * N * sizeof(float),
                              cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
}

// ============================================================================
// Simulation phase: per-timestep GPU kernel + MPI_Allgatherv of radB[t]
// ============================================================================

// recvcounts/displs (in elements == triangles) for a length-N Allgatherv.
static void allgatherLayout(size_t N, std::vector<int>& counts, std::vector<int>& displs) {
    counts.resize(g_mpiSize);
    displs.resize(g_mpiSize);
    int offset = 0;
    for (int r = 0; r < g_mpiSize; ++r) {
        auto [b, e] = rowRange(N, r, g_mpiSize);
        counts[r] = static_cast<int>(e - b);
        displs[r] = offset;
        offset += counts[r];
    }
}

void runSimulation(SimulationState& state, DeviceBuffers& dev) {
    const int N = static_cast<int>(state.numTriangles);
    const int T = static_cast<int>(state.numTimesteps);
    const int localRows = static_cast<int>(state.numLocalRows);
    const float rhoVal = state.rho.empty() ? 0.0f : state.rho[state.sourceIndex];
    const int sourceOn = T / 2;

    std::vector<int> counts, displs;
    allgatherLayout(state.numTriangles, counts, displs);

    std::vector<float> localSlice(static_cast<size_t>(localRows));
    std::vector<float> fullSlice(static_cast<size_t>(N));

    if (g_isRoot) printf("Running wave propagation simulation...\n");

    const dim3 block(256);
    const dim3 grid((localRows + block.x - 1) / block.x);

    for (int t = 0; t < T; ++t) {
        if (localRows > 0) {
            simKernel<<<grid, block>>>(dev.kijLocal, dev.tauLocal, dev.areas,
                                       dev.radB, rhoVal,
                                       (int)state.sourceIndex, t, sourceOn,
                                       N, localRows, (int)state.rowBegin);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(localSlice.data(),
                                  dev.radB + (size_t)t * N + state.rowBegin,
                                  (size_t)localRows * sizeof(float),
                                  cudaMemcpyDeviceToHost));
        }
        // Assemble the full radB[t] row on every rank.
        MPI_Allgatherv(localSlice.data(), localRows, MPI_FLOAT,
                       fullSlice.data(), counts.data(), displs.data(), MPI_FLOAT,
                       MPI_COMM_WORLD);
        // Store in host state and push back so the device holds the complete
        // radiosity history needed by later timesteps.
        std::copy(fullSlice.begin(), fullSlice.end(), state.radB.begin() + (size_t)t * N);
        CUDA_CHECK(cudaMemcpyAsync(dev.radB + (size_t)t * N, fullSlice.data(),
                                   (size_t)N * sizeof(float),
                                   cudaMemcpyHostToDevice, 0));
        CUDA_CHECK(cudaStreamSynchronize(0));

        if (g_isRoot && ((t + 1) % 10 == 0 || t + 1 == T)) {
            if (g_isRoot) printf("  Timestep %d/%d\n", t + 1, T);
        }
    }
}

// ============================================================================
// Distance computation (CUDA, local rows; then Allgatherv)
// ============================================================================

void computeDistances(SimulationState& state, DeviceBuffers& dev) {
    const int N = static_cast<int>(state.numTriangles);
    const int T = static_cast<int>(state.numTimesteps);
    const int localRows = static_cast<int>(state.numLocalRows);

    if (g_isRoot) printf("Computing distances via cross-correlation...\n");

    if (localRows > 0) {
        const dim3 block(256);
        const dim3 grid((localRows + block.x - 1) / block.x);
        distKernel<<<grid, block>>>(dev.radB, dev.distLocal,
                                    (int)state.sourceIndex, T, N,
                                    localRows, (int)state.rowBegin);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    std::vector<float> localDist(static_cast<size_t>(std::max(localRows, 0)));
    if (localRows > 0) {
        CUDA_CHECK(cudaMemcpy(localDist.data(), dev.distLocal,
                              (size_t)localRows * sizeof(float),
                              cudaMemcpyDeviceToHost));
    }
    std::vector<int> counts, displs;
    allgatherLayout(state.numTriangles, counts, displs);
    MPI_Allgatherv(localDist.data(), localRows, MPI_FLOAT,
                   state.distances.data(), counts.data(), displs.data(), MPI_FLOAT,
                   MPI_COMM_WORLD);
}

// ============================================================================
// Validation (distributed reductions; rank 0 prints)
// ============================================================================

bool validateResults(const SimulationState& state) {
    if (g_isRoot) printf("\nValidation:\n");

    bool allNonNegative = true;
    val_t minDist = std::numeric_limits<val_t>::max();
    val_t maxDist = std::numeric_limits<val_t>::lowest();
    val_t sumDist = ZERO;
    int nonZeroCount = 0;

    for (size_t i = 0; i < state.numTriangles; ++i) {
        val_t d = state.distances[i];
        if (d < 0) {
            allNonNegative = false;
            if (g_isRoot) printf("  ERROR: Negative distance at triangle %zu: %f\n", i, d);
        }
        if (!std::isfinite(d)) {
            if (g_isRoot) printf("  ERROR: Non-finite distance at triangle %zu: %f\n", i, d);
            return false;
        }
        minDist = std::min(minDist, d);
        maxDist = std::max(maxDist, d);
        sumDist += d;
        if (d > EPSILON) nonZeroCount++;
    }

    if (g_isRoot) printf("  Distance range: [%.4f, %.4f]\n", minDist, maxDist);
    if (g_isRoot) printf("  Average distance: %.4f\n", sumDist / static_cast<val_t>(state.numTriangles));
    if (g_isRoot) printf("  Non-zero distances: %d/%zu\n", nonZeroCount, state.numTriangles);

    val_t srcDist = state.distances[state.sourceIndex];
    if (srcDist > WAVE_SPEED * 2) {
        if (g_isRoot) printf("  WARNING: Source triangle distance is non-zero: %.4f\n", srcDist);
    }

    // Triangles receiving energy: local partial count (OpenMP) + MPI sum.
    long long localReceived = 0;
    #pragma omp parallel for reduction(+:localReceived) schedule(static)
    for (size_t li = 0; li < state.numLocalRows; ++li) {
        const size_t i = state.rowBegin + li;
        for (size_t t = 0; t < state.numTimesteps; ++t) {
            if (state.radB[state.idxTN(t, i)] > EPSILON) { localReceived++; break; }
        }
    }
    long long receivedEnergy = 0;
    MPI_Allreduce(&localReceived, &receivedEnergy, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if (g_isRoot) printf("  Triangles receiving energy: %lld/%zu\n", receivedEnergy, state.numTriangles);

    if (receivedEnergy == 0) {
        if (g_isRoot) printf("  ERROR: No triangles received energy - simulation failed\n");
        return false;
    }

    // Non-zero form factors: local partial count (OpenMP) + MPI sum.
    long long localKij = 0;
    #pragma omp parallel for reduction(+:localKij) schedule(static)
    for (size_t k = 0; k < state.kijLocal.size(); ++k) {
        if (state.kijLocal[k] > EPSILON) localKij++;
    }
    long long nonZeroKij = 0;
    MPI_Allreduce(&localKij, &nonZeroKij, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    const size_t totalKij = state.numTriangles * state.numTriangles;
    if (g_isRoot) printf("  Non-zero form factors: %lld/%zu (%.2f%%)\n",
           nonZeroKij, totalKij,
           100.0f * static_cast<float>(nonZeroKij) / static_cast<val_t>(totalKij));

    if (nonZeroKij == 0) {
        if (g_isRoot) printf("  ERROR: All form factors are zero - visibility computation failed\n");
        return false;
    }

    if (!allNonNegative) {
        return false;
    }

    if (g_isRoot) printf("  Validation: PASSED\n");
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

int getSubdivisionsForTriangleCount(int targetTriangles) {
    int subdivisions = 0;
    int triangles = 20;
    while (triangles < targetTriangles && subdivisions < 6) {
        subdivisions++;
        triangles *= 4;
    }
    return subdivisions;
}

void printUsage(const char* progName) {
    if (g_isRoot) printf("Usage: %s [options]\n", progName);
    if (g_isRoot) printf("Options:\n");
    if (g_isRoot) printf("  -n <num>     Target number of triangles (default: 320)\n");
    if (g_isRoot) printf("               Actual count will be rounded to nearest icosphere level:\n");
    if (g_isRoot) printf("               20, 80, 320, 1280, 5120, 20480\n");
    if (g_isRoot) printf("  -t <num>     Number of timesteps (default: 50)\n");
    if (g_isRoot) printf("  -s <num>     Source triangle index (default: 0)\n");
    if (g_isRoot) printf("  -r <val>     Reflectivity 0.0-1.0 (default: 0.8)\n");
    if (g_isRoot) printf("  -v           Enable validation\n");
    if (g_isRoot) printf("  -o           Print results for external validation\n");
    if (g_isRoot) printf("  -h           Show this help message\n");
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &g_mpiRank);
    MPI_Comm_size(MPI_COMM_WORLD, &g_mpiSize);
    g_isRoot = (g_mpiRank == 0);

    // Hybrid layout: split the node's cores evenly among MPI ranks unless
    // the launcher already pinned the per-rank OpenMP team size.
    if (std::getenv("OMP_NUM_THREADS") == nullptr) {
        int procs = omp_get_num_procs();
        if (procs > 0 && g_mpiSize > 0) {
            omp_set_num_threads(std::max(1, procs / g_mpiSize));
        }
    }

    // One CUDA device per MPI rank on this node.
    {
        MPI_Comm localComm;
        int localRank = g_mpiRank;
        if (MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, g_mpiRank, MPI_INFO_NULL, &localComm) == MPI_SUCCESS) {
            MPI_Comm_rank(localComm, &localRank);
            MPI_Comm_free(&localComm);
        }
        int devCount = 1;
        CUDA_CHECK(cudaGetDeviceCount(&devCount));
        if (devCount < 1) devCount = 1;
        CUDA_CHECK(cudaSetDevice(localRank % devCount));
    }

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
            if (g_isRoot) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (g_isRoot) {
                if (g_isRoot) printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    int subdivisions = getSubdivisionsForTriangleCount(targetTriangles);

    if (g_isRoot) {
        if (g_isRoot) printf("Room Response Simulation Benchmark\n");
        if (g_isRoot) printf("===================================\n");
        if (g_isRoot) printf("Target triangles: %d (using %d subdivisions)\n", targetTriangles, subdivisions);
        if (g_isRoot) printf("Timesteps: %d\n", timesteps);
        if (g_isRoot) printf("Source triangle: %d\n", sourceIdx);
        if (g_isRoot) printf("Reflectivity: %.2f\n", reflectivity);
        if (g_isRoot) printf("Validation: %s\n", validate ? "enabled" : "disabled");
        if (g_isRoot) printf("\n");
    }

    SimulationState state;
    initializeSimulation(state, subdivisions, static_cast<size_t>(timesteps),
                         static_cast<size_t>(sourceIdx), reflectivity);

    DeviceBuffers dev = setupDevice(state);

    if (g_isRoot) printf("\n");

    MPI_Barrier(MPI_COMM_WORLD);
    auto startPre = std::chrono::high_resolution_clock::now();
    computePrecomputation(state, dev);
    MPI_Barrier(MPI_COMM_WORLD);
    auto endPre = std::chrono::high_resolution_clock::now();
    auto preDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endPre - startPre).count();

    if (g_isRoot) {
        if (g_isRoot) printf("Precomputation time: %ld ms\n", preDuration);
        if (g_isRoot) printf("\n");
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto startSim = std::chrono::high_resolution_clock::now();
    runSimulation(state, dev);
    MPI_Barrier(MPI_COMM_WORLD);
    auto endSim = std::chrono::high_resolution_clock::now();
    auto simDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endSim - startSim).count();

    if (g_isRoot) {
        if (g_isRoot) printf("Simulation time: %ld ms\n", simDuration);
        if (g_isRoot) printf("\n");
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto startDist = std::chrono::high_resolution_clock::now();
    computeDistances(state, dev);
    MPI_Barrier(MPI_COMM_WORLD);
    auto endDist = std::chrono::high_resolution_clock::now();
    auto distDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endDist - startDist).count();

    if (g_isRoot) printf("Distance computation time: %ld ms\n", distDuration);

    long totalTime = preDuration + simDuration + distDuration;
    if (g_isRoot) printf("\nTotal computation time: %ld ms\n", totalTime);

    size_t n = state.numTriangles;
    size_t t = state.numTimesteps;
    double kijOps = static_cast<double>(n * n);
    double simOps = static_cast<double>(n * n * t);
    double distOps = static_cast<double>(n * t * t);

    uint64_t hash = computeHash(state);

    if (g_isRoot) {
        if (g_isRoot) printf("\nPerformance:\n");
        if (g_isRoot) printf("  Triangles: %zu\n", n);
        if (g_isRoot) printf("  Timesteps: %zu\n", t);
        if (g_isRoot) printf("  Form factor computations: %.2e\n", kijOps);
        if (g_isRoot) printf("  Simulation operations: %.2e\n", simOps);
        if (g_isRoot) printf("  Distance computations: %.2e\n", distOps);
        if (g_isRoot) printf("  Total time per triangle: %.4f ms\n", static_cast<double>(totalTime) / n);

        size_t memKij = n * n * sizeof(val_t);
        size_t memTau = n * n * sizeof(int);
        size_t memRad = 2 * t * n * sizeof(val_t);
        size_t totalMem = memKij + memTau + memRad;
        if (g_isRoot) printf("  Memory usage: %.2f MB\n", totalMem / (1024.0 * 1024.0));
        if (g_isRoot) printf("  Result hash: %016lX\n", hash);
        if (g_isRoot) printf("\n");
    }

    if (printResults && g_isRoot) {
        std::vector<double> distData(state.distances.begin(), state.distances.end());
        print_results(distData, "Distances");
    }

    freeDevice(dev);
    CUDA_CHECK(cudaDeviceSynchronize());

    int exitCode = 0;
    if (validate) {
        // All ranks must enter: validation performs MPI reductions internally
        // (only rank 0 prints).  All ranks hold identical full distances, so
        // they agree on the result.
        bool ok = validateResults(state);
        if (!ok) exitCode = 1;
    }

    MPI_Finalize();
    return exitCode;
}
