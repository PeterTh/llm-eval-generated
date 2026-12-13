/**
 * Room Response Simulation Benchmark -- hybrid MPI + OpenMP + CUDA version.
 *
 * Parallelization strategy (all problem sizes, unconditionally):
 *  - MPI: 1D row partition of the triangle index range. Each rank owns a
 *    contiguous block of receiver rows i for every phase (form factors,
 *    time delays, wave propagation, cross-correlation). Wave propagation
 *    needs all triangles' radiosity at earlier timesteps, so after each
 *    timestep ranks exchange their radiosity row segment with
 *    MPI_Allgatherv. Distances are gathered to rank 0 at the end.
 *  - CUDA: one GPU per MPI rank (rank % deviceCount). The heavy kernels --
 *    octree-accelerated form-factor visibility, time delays, the per-timestep
 *    propagation step and the cross-correlation -- run on the device. The
 *    octree is flattened into plain arrays for iterative device traversal.
 *  - OpenMP: host-side work inside each rank -- triangle areas/centres,
 *    turning the deterministic MT19937 uniform stream into sample points
 *    (overlapped with GPU work via double-buffered block pipelines), and
 *    validation reductions.
 *
 * Correctness / semantics: the sample points are generated on the host from
 * the exact same MT19937 stream (seed 42) and in the exact same order as the
 * sequential program (per non-culled pair, 16 rays x 4 uniforms). Each rank
 * discards the draws belonging to earlier rows, so Kij values are identical
 * to the sequential run. Summation orders in the simulation and correlation
 * kernels also match the original loops.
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
#include <sched.h>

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

// MPI globals
static int g_rank = 0;
static int g_size = 1;
static inline bool isRank0() { return g_rank == 0; }

// Contiguous 1D partition of [0,n) over g_size ranks.
static void rowPartition(size_t n, int rank, int size, size_t& start, size_t& count) {
    size_t chunk = (size > 0) ? n / static_cast<size_t>(size) : n;
    size_t rem = (size > 0) ? n % static_cast<size_t>(size) : 0;
    size_t r = static_cast<size_t>(rank);
    start = r * chunk + std::min(r, rem);
    count = chunk + (r < rem ? 1 : 0);
}

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                    \
                         cudaGetErrorString(_e), __FILE__, __LINE__);           \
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
// Triangle-Box Overlap Test (octree construction, host)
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
// Octree for Spatial Acceleration (host build; flattened for the GPU)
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
// Mesh Generation: Icosphere (host, identical on every rank)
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
// Random Number Generation (host MT19937 stream, seed 42)
// ============================================================================

// Fast MT19937 producing bit-identical output to
// std::mt19937 + std::uniform_real_distribution<float>(0,1) (verified:
// libstdc++'s generate_canonical<float> for a 32-bit engine is
// engine() * 2^-32). The twist uses the segmented form (no modulo), and
// the state is a plain array so rank 0 can checkpoint/broadcast the exact
// stream position for each MPI rank's row block.
class RandomGenerator {
public:
    uint32_t mt[624];
    uint32_t outb[624];   // tempered current block (valid iff outValid)
    int idx;              // position in current block, 624 => advance block
    bool outValid;
    explicit RandomGenerator(uint32_t seed = 42) : idx(624), outValid(false) {
        mt[0] = seed;
        for (int i = 1; i < 624; ++i)
            mt[i] = 1812433253u * (mt[i-1] ^ (mt[i-1] >> 30)) + (uint32_t)i;
    }
    void twist() {
        for (int i = 0; i < 227; ++i) {
            uint32_t y = (mt[i] & 0x80000000u) | (mt[i+1] & 0x7fffffffu);
            mt[i] = mt[i+397] ^ (y >> 1) ^ (y & 1 ? 0x9908b0dfu : 0u);
        }
        for (int i = 227; i < 623; ++i) {
            uint32_t y = (mt[i] & 0x80000000u) | (mt[i+1] & 0x7fffffffu);
            mt[i] = mt[i-227] ^ (y >> 1) ^ (y & 1 ? 0x9908b0dfu : 0u);
        }
        {
            uint32_t y = (mt[623] & 0x80000000u) | (mt[0] & 0x7fffffffu);
            mt[623] = mt[396] ^ (y >> 1) ^ (y & 1 ? 0x9908b0dfu : 0u);
        }
        idx = 0;
        outValid = false;
    }
    void temperBlock() {
        for (int i = 0; i < 624; ++i) {
            uint32_t y = mt[i];
            y ^= y >> 11;
            y ^= (y << 7) & 0x9d2c5680u;
            y ^= (y << 15) & 0xefc60000u;
            y ^= y >> 18;
            outb[i] = y;
        }
        outValid = true;
    }
    uint32_t next() {
        if (idx >= 624) twist();
        if (!outValid) temperBlock();
        return outb[idx++];
    }
    val_t rand() { return (val_t)next() * (1.0f/4294967296.0f); }
    // Fill count floats with consecutive uniforms (blockwise conversion).
    void fillFloats(val_t* dst, size_t count) {
        while (count > 0) {
            if (idx >= 624) twist();
            if (!outValid) temperBlock();
            size_t avail = (size_t)(624 - idx);
            size_t take = avail < count ? avail : count;
            for (size_t k = 0; k < take; ++k)
                dst[k] = (val_t)outb[idx + (int)k] * (1.0f/4294967296.0f);
            idx += (int)take;
            dst += take;
            count -= take;
        }
    }
    void discard(uint64_t n) {
        while (n > 0) {
            if (idx >= 624) twist();
            uint64_t avail = (uint64_t)(624 - idx);
            if (n < avail) { idx += (int)n; break; }
            n -= avail;
            idx = 624;
            outValid = false;
        }
    }
};

// ============================================================================
// Simulation State
// Rows [rowStart, rowStart+rowCount) of kij/tau/distances are owned by this
// MPI rank; radB/radE are replicated in full on every rank.
// ============================================================================

struct SimulationState {
    size_t numTriangles = 0;
    size_t numTimesteps = 0;
    size_t rowStart = 0;
    size_t rowCount = 0;

    std::vector<Triangle> triangles;
    std::vector<Vec3> centers;
    std::vector<val_t> areas;
    std::vector<val_t> rho;
    std::vector<val_t> kij;         // local rows only: rowCount x N, row-major
    std::vector<int> tau;           // local rows only (host copy unused beyond sizing)
    std::vector<val_t> radE;        // T x N (replicated)
    std::vector<val_t> radB;        // T x N (replicated, via Allgatherv rows)
    std::vector<val_t> distances;   // N (full after final gather on every rank)

    Octree octree;
    size_t sourceIndex = 0;

    size_t idx2d(size_t localRow, size_t j) const { return localRow * numTriangles + j; }
    size_t idxTN(size_t t, size_t n) const { return t * numTriangles + n; }
};

void initializeSimulation(SimulationState& state, int subdivisions, size_t timesteps,
                          size_t sourceIdx, val_t reflectivity) {
    IcosphereMesh mesh(subdivisions, 10.0f);
    state.triangles = std::move(mesh.triangles);
    state.numTriangles = state.triangles.size();
    state.numTimesteps = timesteps;
    state.sourceIndex = state.numTriangles ? sourceIdx % state.numTriangles : 0;

    rowPartition(state.numTriangles, g_rank, g_size, state.rowStart, state.rowCount);

    if (isRank0()) printf("Generated icosphere mesh with %zu triangles\n", state.numTriangles);

    if (isRank0()) printf("Building octree...\n");
    state.octree.build(state.triangles);

    const size_t n = state.numTriangles;
    state.areas.resize(n);
    state.centers.resize(n);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        state.areas[i] = state.triangles[i].area();
        state.centers[i] = state.triangles[i].center();
    }

    state.rho.assign(n, reflectivity);
    state.kij.assign(state.rowCount * n, ZERO);
    state.tau.assign(state.rowCount * n, 0);
    state.radE.assign(timesteps * n, ZERO);
    state.radB.assign(timesteps * n, ZERO);
    state.distances.assign(n, ZERO);

    size_t timeOff = timesteps / 2;
    for (size_t t = 0; t < timeOff; ++t) {
        state.radE[state.idxTN(t, state.sourceIndex)] = 1.0f;
    }
}

// ============================================================================
// GPU data structures and kernels
// ============================================================================

struct GpuTri {
    float a[3], b[3], c[3], nrm[3];
};

struct GpuNode {
    float center[3];
    float half[3];
    int child[8];
    int triStart;
    int triCount;
};

__device__ __forceinline__ float devDot(const float* a, const float* b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

__device__ __forceinline__ float devRayTri(const float* orig, const float* dir,
                                           const float* v0, const float* v1, const float* v2) {
    float e1[3] = {v1[0]-v0[0], v1[1]-v0[1], v1[2]-v0[2]};
    float e2[3] = {v2[0]-v0[0], v2[1]-v0[1], v2[2]-v0[2]};
    float pvec[3] = {dir[1]*e2[2]-dir[2]*e2[1], dir[2]*e2[0]-dir[0]*e2[2], dir[0]*e2[1]-dir[1]*e2[0]};
    float det = devDot(e1, pvec);
    if (fabsf(det) < 1e-6f) return 3.402823466e38f;
    float invDet = 1.0f / det;
    float tvec[3] = {orig[0]-v0[0], orig[1]-v0[1], orig[2]-v0[2]};
    float u = devDot(tvec, pvec) * invDet;
    if (u < 0.0f || u > 1.0f) return 3.402823466e38f;
    float qvec[3] = {tvec[1]*e1[2]-tvec[2]*e1[1], tvec[2]*e1[0]-tvec[0]*e1[2], tvec[0]*e1[1]-tvec[1]*e1[0]};
    float v = devDot(dir, qvec) * invDet;
    if (v < 0.0f || u + v > 1.0f) return 3.402823466e38f;
    return devDot(e2, qvec) * invDet;
}

__device__ __forceinline__ bool devNodeHit(const GpuNode& node, const float* p1, const float* p2) {
    float d[3] = {(p2[0]-p1[0])*0.5f, (p2[1]-p1[1])*0.5f, (p2[2]-p1[2])*0.5f};
    float c[3] = {p1[0]+d[0]-node.center[0], p1[1]+d[1]-node.center[1], p1[2]+d[2]-node.center[2]};
    float ad[3] = {fabsf(d[0]), fabsf(d[1]), fabsf(d[2])};
    const float eps = 1e-6f;
    if (fabsf(c[0]) > node.half[0] + ad[0]) return false;
    if (fabsf(c[1]) > node.half[1] + ad[1]) return false;
    if (fabsf(c[2]) > node.half[2] + ad[2]) return false;
    if (fabsf(d[1]*c[2] - d[2]*c[1]) > node.half[1]*ad[2] + node.half[2]*ad[1] + eps) return false;
    if (fabsf(d[2]*c[0] - d[0]*c[2]) > node.half[2]*ad[0] + node.half[0]*ad[2] + eps) return false;
    if (fabsf(d[0]*c[1] - d[1]*c[0]) > node.half[0]*ad[1] + node.half[1]*ad[0] + eps) return false;
    return true;
}

__device__ __forceinline__ bool devRayBlocked(const float* from, const float* to,
                                               int srcIdx, int dstIdx,
                                               const GpuTri* tris,
                                               const GpuNode* nodes, const int* leafIdx) {
    float dirv[3] = {to[0]-from[0], to[1]-from[1], to[2]-from[2]};
    float rayLen = sqrtf(dirv[0]*dirv[0] + dirv[1]*dirv[1] + dirv[2]*dirv[2]);
    if (rayLen < 1e-6f) return true;
    float dirN[3] = {dirv[0]/rayLen, dirv[1]/rayLen, dirv[2]/rayLen};
    int stack[128];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        const GpuNode& node = nodes[stack[--sp]];
        if (node.triCount > 0) {
            for (int k = 0; k < node.triCount; ++k) {
                int idx = leafIdx[node.triStart + k];
                if (idx == srcIdx || idx == dstIdx) continue;
                const GpuTri& tri = tris[idx];
                float dist = devRayTri(from, dirN, tri.a, tri.b, tri.c);
                if (dist > 1e-6f && dist < rayLen - 1e-6f) return true;
            }
        } else {
            for (int c = 7; c >= 0; --c) {
                int ch = node.child[c];
                if (ch >= 0 && sp < 128 && devNodeHit(nodes[ch], from, to)) {
                    stack[sp++] = ch;
                }
            }
        }
    }
    return false;
}

// One thread per (local row, j) pair in this block of rows. Sample points for
// the block are in pts: ((localRow*N + j)*NUM_RAYS + r)*6 + {pI xyz, pJ xyz}.
// Culled/diagonal pairs are marked by a NaN first coordinate (decided on host).
__global__ void formFactorKernel(const GpuTri* tris, const GpuNode* nodes, const int* leafIdx,
                                 const float* pts, int N, int blockRowStart,
                                 int blockRows, float* __restrict__ out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = blockRows * N;
    if (idx >= total) return;
    int lr = idx / N;
    int j = idx - lr * N;
    int i = blockRowStart + lr;
    float kij = 0.0f;
    if (i != j) {
        const float* pp = pts + ((size_t)idx * 16) * 6;
        if (!(pp[0] != pp[0])) {  // not NaN -> not culled on host
            const GpuTri& triI = tris[i];
            const GpuTri& triJ = tris[j];
            if (devDot(triI.nrm, triJ.nrm) <= 0.99f) {
                for (int r = 0; r < 16; ++r) {
                    const float* pI = pp + r * 6;
                    const float* pJ = pI + 3;
                    if (devRayBlocked(pI, pJ, i, j, tris, nodes, leafIdx)) continue;
                    float v[3] = {pJ[0]-pI[0], pJ[1]-pI[1], pJ[2]-pI[2]};
                    float distSqr = v[0]*v[0] + v[1]*v[1] + v[2]*v[2];
                    if (distSqr < 1e-6f) continue;
                    float vNorm = sqrtf(distSqr);
                    float cosI = devDot(v, triI.nrm) / vNorm;
                    float cosJ = -(devDot(v, triJ.nrm)) / vNorm;
                    cosI = cosI > 0.0f ? cosI : 0.0f;
                    cosJ = cosJ > 0.0f ? cosJ : 0.0f;
                    if (cosI <= 0.0f || cosJ <= 0.0f) continue;
                    kij += (cosI * cosJ) / (3.14159265358979323846f * distSqr);
                }
            }
        }
    }
    out[idx] = kij * (1.0f / 16.0f);
}

__global__ void tauKernel(const float* __restrict__ centers, int N, int rowStart,
                          int rowCount, int* __restrict__ tau) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rowCount * N;
    if (idx >= total) return;
    int lr = idx / N;
    int j = idx - lr * N;
    int i = rowStart + lr;
    if (i == j) { tau[idx] = 0; return; }
    const float* ci = centers + (size_t)i * 3;
    const float* cj = centers + (size_t)j * 3;
    float dx = ci[0]-cj[0], dy = ci[1]-cj[1], dz = ci[2]-cj[2];
    float dist = sqrtf(dx*dx + dy*dy + dz*dz);
    tau[idx] = (int)ceilf(dist * 2.0f);
}

// In-place: kij -> w = min(kij*area_j, 1) for kij>0 (0 diag / non-positive).
__global__ void weightKernel(float* __restrict__ w, const float* __restrict__ areas,
                             int N, int rowStart, int rowCount) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rowCount * N;
    if (idx >= total) return;
    int lr = idx / N;
    int j = idx - lr * N;
    int i = rowStart + lr;
    float kij = w[idx];
    if (i == j || kij <= 0.0f) { w[idx] = 0.0f; return; }
    float v = kij * areas[j];
    w[idx] = v < 1.0f ? v : 1.0f;
}

// One thread per owned receiver triangle; sequential j accumulation matches
// the original summation order. radB rows < t are complete (exchanged).
__global__ void simStepKernel(const float* __restrict__ w, const int* __restrict__ tau,
                              const float* __restrict__ radB, const float* __restrict__ radE,
                              const float* __restrict__ rho,
                              int N, int rowStart, int rowCount, int t) {
    int lr = blockIdx.x * blockDim.x + threadIdx.x;
    if (lr >= rowCount) return;
    int i = rowStart + lr;
    const float* wRow = w + (size_t)lr * N;
    const int* tauRow = tau + (size_t)lr * N;
    float sumB = 0.0f;
    for (int j = 0; j < N; ++j) {
        float wij = wRow[j];
        if (wij <= 0.0f) continue;
        int tauij = tauRow[j];
        if (t < tauij) continue;
        float radJ = radB[(size_t)(t - tauij) * N + j];
        if (radJ <= 0.0f) continue;
        sumB += wij * radJ;
    }
    ((float*)radB)[(size_t)t * N + i] = rho[i] * sumB + radE[(size_t)t * N + i];
}

__global__ void corrKernel(const float* __restrict__ radB, int N, int T,
                           int rowStart, int rowCount, int srcIdx,
                           float* __restrict__ corr) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rowCount * T;
    if (idx >= total) return;
    int lr = idx / T;
    int lag = idx - lr * T;
    int i = rowStart + lr;
    float sum = 0.0f;
    for (int tt = lag; tt < T; ++tt) {
        sum += radB[(size_t)(tt - lag) * N + srcIdx] * radB[(size_t)tt * N + i];
    }
    corr[idx] = sum;
}

__global__ void argmaxKernel(const float* __restrict__ corr, int T, int rowCount,
                             float* __restrict__ distances) {
    int lr = blockIdx.x * blockDim.x + threadIdx.x;
    if (lr >= rowCount) return;
    float maxCorr = 0.0f;
    int bestT = 0;
    const float* row = corr + (size_t)lr * T;
    for (int t = 0; t < T; ++t) {
        if (row[t] > maxCorr) { maxCorr = row[t]; bestT = t; }
    }
    distances[lr] = 0.5f * (float)bestT;
}

// ============================================================================
// GPU context (per MPI rank)
// ============================================================================

struct GpuContext {
    int device = 0;
    GpuTri* tris = nullptr;        // N
    GpuNode* nodes = nullptr;      // numNodes
    int* leafIdx = nullptr;        // N-ish (per-leaf membership, may repeat)
    float* centers = nullptr;      // N x 3
    float* areas = nullptr;        // N
    float* rho = nullptr;          // N
    float* radE = nullptr;         // T x N
    float* radB = nullptr;         // T x N
    float* kij = nullptr;          // rowCount x N (later weighted in place)
    int* tau = nullptr;            // rowCount x N
    int numNodes = 0;
    cudaStream_t streams[2] = {nullptr, nullptr};
    float* ptsHost[2] = {nullptr, nullptr};   // pinned
    float* ptsDev[2] = {nullptr, nullptr};
    size_t ptsCapFloats = 0;
};

static int flattenOctree(const Octree& node, std::vector<GpuNode>& nodes,
                         std::vector<int>& leafIdx) {
    int idx = static_cast<int>(nodes.size());
    nodes.push_back(GpuNode());
    nodes[idx].center[0] = node.center.x;
    nodes[idx].center[1] = node.center.y;
    nodes[idx].center[2] = node.center.z;
    nodes[idx].half[0] = node.halfExtent.x;
    nodes[idx].half[1] = node.halfExtent.y;
    nodes[idx].half[2] = node.halfExtent.z;
    for (int c = 0; c < 8; ++c) nodes[idx].child[c] = -1;
    nodes[idx].triStart = -1;
    nodes[idx].triCount = 0;
    if (!node.triangleIndices.empty()) {
        nodes[idx].triStart = static_cast<int>(leafIdx.size());
        nodes[idx].triCount = static_cast<int>(node.triangleIndices.size());
        for (size_t t : node.triangleIndices) leafIdx.push_back(static_cast<int>(t));
    } else {
        for (int c = 0; c < 8; ++c) {
            if (node.children[c]) {
                int ci = flattenOctree(*node.children[c], nodes, leafIdx);
                nodes[idx].child[c] = ci;
            }
        }
    }
    return idx;
}

static GpuContext g_gpu;
static bool g_gpuReady = false;

static void gpuSetup(SimulationState& state) {
    int devCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&devCount));
    if (devCount <= 0) {
        std::fprintf(stderr, "No CUDA devices available\n");
        std::exit(1);
    }
    g_gpu.device = ((g_rank % devCount) + devCount) % devCount;
    CUDA_CHECK(cudaSetDevice(g_gpu.device));

    const size_t n = state.numTriangles;
    const size_t tn = state.numTimesteps * n;
    const size_t localPairs = state.rowCount * n;

    std::vector<GpuTri> tris(n);
    for (size_t i = 0; i < n; ++i) {
        tris[i].a[0]=state.triangles[i].a.x; tris[i].a[1]=state.triangles[i].a.y; tris[i].a[2]=state.triangles[i].a.z;
        tris[i].b[0]=state.triangles[i].b.x; tris[i].b[1]=state.triangles[i].b.y; tris[i].b[2]=state.triangles[i].b.z;
        tris[i].c[0]=state.triangles[i].c.x; tris[i].c[1]=state.triangles[i].c.y; tris[i].c[2]=state.triangles[i].c.z;
        tris[i].nrm[0]=state.triangles[i].normal().x;
        tris[i].nrm[1]=state.triangles[i].normal().y;
        tris[i].nrm[2]=state.triangles[i].normal().z;
    }
    std::vector<GpuNode> nodes;
    std::vector<int> leafIdx;
    nodes.reserve(1024);
    if (n > 0) flattenOctree(state.octree, nodes, leafIdx);
    g_gpu.numNodes = static_cast<int>(nodes.size());

    std::vector<float> centers(n * 3);
    for (size_t i = 0; i < n; ++i) {
        centers[i*3+0] = state.centers[i].x;
        centers[i*3+1] = state.centers[i].y;
        centers[i*3+2] = state.centers[i].z;
    }

    CUDA_CHECK(cudaMalloc(&g_gpu.tris, std::max<size_t>(1, n * sizeof(GpuTri))));
    CUDA_CHECK(cudaMalloc(&g_gpu.nodes, std::max<size_t>(1, nodes.size() * sizeof(GpuNode))));
    CUDA_CHECK(cudaMalloc(&g_gpu.leafIdx, std::max<size_t>(1, leafIdx.size() * sizeof(int))));
    CUDA_CHECK(cudaMalloc(&g_gpu.centers, std::max<size_t>(1, centers.size() * sizeof(float))));
    CUDA_CHECK(cudaMalloc(&g_gpu.areas, std::max<size_t>(1, n * sizeof(float))));
    CUDA_CHECK(cudaMalloc(&g_gpu.rho, std::max<size_t>(1, n * sizeof(float))));
    CUDA_CHECK(cudaMalloc(&g_gpu.radE, std::max<size_t>(1, tn * sizeof(float))));
    CUDA_CHECK(cudaMalloc(&g_gpu.radB, std::max<size_t>(1, tn * sizeof(float))));
    CUDA_CHECK(cudaMalloc(&g_gpu.kij, std::max<size_t>(1, localPairs * sizeof(float))));
    CUDA_CHECK(cudaMalloc(&g_gpu.tau, std::max<size_t>(1, localPairs * sizeof(int))));

    CUDA_CHECK(cudaMemcpy(g_gpu.tris, tris.data(), n * sizeof(GpuTri), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_gpu.nodes, nodes.data(), nodes.size() * sizeof(GpuNode), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_gpu.leafIdx, leafIdx.data(), leafIdx.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_gpu.centers, centers.data(), centers.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_gpu.areas, state.areas.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_gpu.rho, state.rho.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_gpu.radE, state.radE.data(), tn * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(g_gpu.radB, 0, tn * sizeof(float)));
    CUDA_CHECK(cudaMemset(g_gpu.kij, 0, localPairs * sizeof(float)));

    for (int s = 0; s < 2; ++s) CUDA_CHECK(cudaStreamCreate(&g_gpu.streams[s]));

    // Point pipeline buffers: cap each block at ~16M floats (64 MB).
    const size_t perRow = std::max<size_t>(1, n * NUM_RAYS * 6);
    size_t blockRows = std::max<size_t>(1, (16u * 1024u * 1024u) / perRow);
    blockRows = std::max<size_t>(1, std::min(blockRows, std::max<size_t>(1, state.rowCount)));
    g_gpu.ptsCapFloats = blockRows * perRow;
    for (int s = 0; s < 2; ++s) {
        CUDA_CHECK(cudaHostAlloc(&g_gpu.ptsHost[s], g_gpu.ptsCapFloats * sizeof(float),
                                 cudaHostAllocDefault));
        CUDA_CHECK(cudaMalloc(&g_gpu.ptsDev[s], g_gpu.ptsCapFloats * sizeof(float)));
    }
    g_gpuReady = true;
}

static void gpuTeardown() {
    if (!g_gpuReady) return;
    cudaDeviceSynchronize();
    for (int s = 0; s < 2; ++s) {
        if (g_gpu.streams[s]) cudaStreamDestroy(g_gpu.streams[s]);
        if (g_gpu.ptsHost[s]) cudaFreeHost(g_gpu.ptsHost[s]);
        if (g_gpu.ptsDev[s]) cudaFree(g_gpu.ptsDev[s]);
    }
    cudaFree(g_gpu.tris); cudaFree(g_gpu.nodes); cudaFree(g_gpu.leafIdx);
    cudaFree(g_gpu.centers); cudaFree(g_gpu.areas); cudaFree(g_gpu.rho);
    cudaFree(g_gpu.radE); cudaFree(g_gpu.radB); cudaFree(g_gpu.kij); cudaFree(g_gpu.tau);
    g_gpuReady = false;
}

// ============================================================================
// Precomputation: time delays (GPU)
// ============================================================================

void computeTimeDelays(SimulationState& state) {
    if (isRank0()) printf("Computing time delays (Tau)...\n");
    const size_t localPairs = state.rowCount * state.numTriangles;
    if (localPairs == 0) return;
    int threads = 256;
    size_t blocks = (localPairs + threads - 1) / threads;
    tauKernel<<<(unsigned)blocks, threads>>>(
        g_gpu.centers, (int)state.numTriangles, (int)state.rowStart,
        (int)state.rowCount, g_gpu.tau);
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// Precomputation: form factors (host sample points + GPU visibility)
// ============================================================================

void computeFormFactors(SimulationState& state) {
    const size_t n = state.numTriangles;
    if (isRank0()) printf("Computing form factors (Kij)...\n");
    auto profT0 = std::chrono::steady_clock::now();
    double profA = 0, profB = 0, profWait = 0;

    // Position every rank at its exact place in the MT19937 stream without
    // serial discards: pairs with i!=j and normal dot <= 0.99 consume
    // 16 rays * 4 uniforms, culled pairs consume none. Rank 0 twists
    // (discard-only, no tempering/output) through the stream once,
    // snapshots its state at each rank's starting draw offset, and
    // broadcasts the snapshots; each rank then resumes the identical
    // stream for its own rows.
    RandomGenerator rng(42);
    if (g_size > 1 && n > 0) {
        std::vector<size_t> perRowConsuming(n, 0);
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) {
            const Vec3& ni = state.triangles[i].normal();
            size_t cnt = 0;
            for (size_t j = 0; j < n; ++j) {
                if (i == j) continue;
                if (ni.dot(state.triangles[j].normal()) <= 0.99f) ++cnt;
            }
            perRowConsuming[i] = cnt;
        }
        std::vector<uint64_t> rankOffset(g_size, 0);
        {
            std::vector<uint64_t> rowPrefix(n + 1, 0);
            for (size_t i = 0; i < n; ++i)
                rowPrefix[i + 1] = rowPrefix[i] + perRowConsuming[i] * (uint64_t)(NUM_RAYS * 4);
            for (int r = 0; r < g_size; ++r) {
                size_t s, c;
                rowPartition(n, r, g_size, s, c);
                rankOffset[r] = rowPrefix[s];
            }
        }
        std::vector<std::array<uint32_t, 624>> snaps(g_size), snapOut(g_size);
        std::vector<int> snapIdx(g_size, 624), snapValid(g_size, 0);
        if (isRank0()) {
            uint64_t cur = 0;
            for (int r = 1; r < g_size; ++r) {
                rng.discard(rankOffset[r] - cur);
                cur = rankOffset[r];
                std::memcpy(snaps[r].data(), rng.mt, sizeof(rng.mt));
                std::memcpy(snapOut[r].data(), rng.outb, sizeof(rng.outb));
                snapIdx[r] = rng.idx;
                snapValid[r] = rng.outValid ? 1 : 0;
            }
            rng = RandomGenerator(42);  // rank 0 starts its own segment fresh
        }
        for (int r = 1; r < g_size; ++r) {
            MPI_Bcast(snaps[r].data(), 624, MPI_UINT32_T, 0, MPI_COMM_WORLD);
            MPI_Bcast(snapOut[r].data(), 624, MPI_UINT32_T, 0, MPI_COMM_WORLD);
            MPI_Bcast(&snapIdx[r], 1, MPI_INT, 0, MPI_COMM_WORLD);
            MPI_Bcast(&snapValid[r], 1, MPI_INT, 0, MPI_COMM_WORLD);
            if (g_rank == r) {
                std::memcpy(rng.mt, snaps[r].data(), sizeof(rng.mt));
                std::memcpy(rng.outb, snapOut[r].data(), sizeof(rng.outb));
                rng.idx = snapIdx[r];
                rng.outValid = snapValid[r] != 0;
            }
        }
    }
    profA += std::chrono::duration<double, std::milli>(
                 std::chrono::steady_clock::now() - profT0).count();
    if (state.rowCount == 0 || n == 0) return;

    const size_t perRowFloats = n * NUM_RAYS * 6;
    size_t blockRows = std::max<size_t>(1, g_gpu.ptsCapFloats / std::max<size_t>(1, perRowFloats));
    std::vector<float> uniforms;  // reused per block

    size_t doneRows = 0;
    int blockIdx = 0;
    while (doneRows < state.rowCount) {
        size_t curRows = std::min(blockRows, state.rowCount - doneRows);
        size_t gi0 = state.rowStart + doneRows;  // first global row in block
        size_t pairs = curRows * n;
        auto blkT0 = std::chrono::steady_clock::now();
        uniforms.assign(pairs * NUM_RAYS * 4, 0.0f);

        // Stage A (sequential, reproduces the original stream exactly):
        // uniforms per pair/ray in original order.
        size_t uoff = 0;
        for (size_t lr = 0; lr < curRows; ++lr) {
            size_t i = gi0 + lr;
            const Vec3& ni = state.triangles[i].normal();
            for (size_t j = 0; j < n; ++j, uoff += NUM_RAYS * 4) {
                if (i == j) continue;
                if (ni.dot(state.triangles[j].normal()) > 0.99f) continue;
                rng.fillFloats(&uniforms[uoff], NUM_RAYS * 4);
            }
        }
        profA += std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - blkT0).count();
        blkT0 = std::chrono::steady_clock::now();

        int buf = blockIdx & 1;
        if (blockIdx >= 2) {
            auto wT0 = std::chrono::steady_clock::now();
            CUDA_CHECK(cudaStreamSynchronize(g_gpu.streams[buf]));
            profWait += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - wT0).count();
        }
        float* ptsHost = g_gpu.ptsHost[buf];
        const float nan = std::numeric_limits<float>::quiet_NaN();

        // Stage B (OpenMP): uniforms -> sample points in the pinned buffer.
        // Parallel over rows; inner loops are division-free and the cull
        // test is done once per pair (not once per ray).
#pragma omp parallel for schedule(static) if(curRows > 8)
        for (size_t lr = 0; lr < curRows; ++lr) {
            size_t i = gi0 + lr;
            const Triangle& ti = state.triangles[i];
            float abx = ti.b.x-ti.a.x, aby = ti.b.y-ti.a.y, abz = ti.b.z-ti.a.z;
            float acx = ti.c.x-ti.a.x, acy = ti.c.y-ti.a.y, acz = ti.c.z-ti.a.z;
            for (size_t j = 0; j < n; ++j) {
                size_t pair = lr * n + j;
                float* dstp = ptsHost + pair * NUM_RAYS * 6;
                const Triangle& tj = state.triangles[j];
                if (i == j || ti.normal().dot(tj.normal()) > 0.99f) {
                    for (int k = 0; k < NUM_RAYS * 6; ++k) dstp[k] = nan;
                    continue;
                }
                float abjx = tj.b.x-tj.a.x, abjy = tj.b.y-tj.a.y, abjz = tj.b.z-tj.a.z;
                float acjx = tj.c.x-tj.a.x, acjy = tj.c.y-tj.a.y, acjz = tj.c.z-tj.a.z;
                const float* up = &uniforms[pair * NUM_RAYS * 4];
                for (int r = 0; r < NUM_RAYS; ++r, up += 4, dstp += 6) {
                    float uu = up[0], vv = up[1];
                    if (uu + vv > 1.0f) { uu = 1.0f - uu; vv = 1.0f - vv; }
                    dstp[0] = ti.a.x + abx*uu + acx*vv;
                    dstp[1] = ti.a.y + aby*uu + acy*vv;
                    dstp[2] = ti.a.z + abz*uu + acz*vv;
                    uu = up[2]; vv = up[3];
                    if (uu + vv > 1.0f) { uu = 1.0f - uu; vv = 1.0f - vv; }
                    dstp[3] = tj.a.x + abjx*uu + acjx*vv;
                    dstp[4] = tj.a.y + abjy*uu + acjy*vv;
                    dstp[5] = tj.a.z + abjz*uu + acjz*vv;
                }
            }
        }

        profB += std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - blkT0).count();
        cudaStream_t stream = g_gpu.streams[buf];
        size_t ptsFloats = curRows * perRowFloats;
        CUDA_CHECK(cudaMemcpyAsync(g_gpu.ptsDev[buf], ptsHost,
                                   ptsFloats * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
        int threads = 256;
        size_t blocks = (pairs + threads - 1) / threads;
        formFactorKernel<<<(unsigned)blocks, threads, 0, stream>>>(
            g_gpu.tris, g_gpu.nodes, g_gpu.leafIdx, g_gpu.ptsDev[buf],
            (int)n, (int)gi0, (int)curRows,
            g_gpu.kij + doneRows * n);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(state.kij.data() + doneRows * n,
                                   g_gpu.kij + doneRows * n,
                                   pairs * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        doneRows += curRows;
        ++blockIdx;
        if (isRank0()) {
            size_t gdone = state.rowStart + doneRows;
            if (doneRows == state.rowCount || (gdone % 100) < curRows)
                printf("  Progress: %zu/%zu triangles\n", gdone, n);
        }
    }
    {
        auto wT0 = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaDeviceSynchronize());
        profWait += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - wT0).count();
    }
    if (std::getenv("ROOMSIM_PROFILE")) {
        std::fprintf(stderr,
                     "[profile rank %d] stageA=%.0fms stageB=%.0fms gpuWait=%.0fms rows=%zu\n",
                     g_rank, profA, profB, profWait, state.rowCount);
    }

    // Convert device copy to simulation weights in place.
    size_t localPairs = state.rowCount * n;
    int threads = 256;
    size_t blocks = (localPairs + threads - 1) / threads;
    if (localPairs > 0) {
        weightKernel<<<(unsigned)blocks, threads>>>(
            g_gpu.kij, g_gpu.areas, (int)n, (int)state.rowStart, (int)state.rowCount);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
}

// ============================================================================
// Simulation phase (GPU timesteps + MPI row exchange each step)
// ============================================================================

void runSimulation(SimulationState& state) {
    const size_t n = state.numTriangles;
    if (isRank0()) printf("Running wave propagation simulation...\n");

    // Allgatherv layout for one radiosity row (timestep row of length N).
    std::vector<int> recvCounts(g_size), recvDispls(g_size);
    for (int r = 0; r < g_size; ++r) {
        size_t s, c;
        rowPartition(n, r, g_size, s, c);
        recvCounts[r] = (int)c;
        recvDispls[r] = (int)s;
    }
    std::vector<float> rowTmp(std::max<size_t>(1, state.rowCount));

    int threads = 256;
    size_t simBlocks = (state.rowCount + threads - 1) / threads;

    for (size_t t = 0; t < state.numTimesteps; ++t) {
        if (state.rowCount > 0) {
            simStepKernel<<<(unsigned)simBlocks, threads>>>(
                g_gpu.kij, g_gpu.tau, g_gpu.radB, g_gpu.radE, g_gpu.rho,
                (int)n, (int)state.rowStart, (int)state.rowCount, (int)t);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(rowTmp.data(),
                                  g_gpu.radB + t * n + state.rowStart,
                                  state.rowCount * sizeof(float),
                                  cudaMemcpyDeviceToHost));
        }
        // Replicate the full radiosity row on every rank (host mirror and GPU).
        MPI_Allgatherv(rowTmp.data(), (int)state.rowCount, MPI_FLOAT,
                       state.radB.data() + t * n, recvCounts.data(),
                       recvDispls.data(), MPI_FLOAT, MPI_COMM_WORLD);
        CUDA_CHECK(cudaMemcpy(g_gpu.radB + t * n, state.radB.data() + t * n,
                              n * sizeof(float), cudaMemcpyHostToDevice));
        if (isRank0() && ((t + 1) % 10 == 0 || t + 1 == state.numTimesteps)) {
            printf("  Timestep %zu/%zu\n", t + 1, state.numTimesteps);
        }
    }
}

// ============================================================================
// Distance computation (GPU cross-correlation + MPI gather)
// ============================================================================

void computeDistances(SimulationState& state) {
    const size_t n = state.numTriangles;
    const size_t T = state.numTimesteps;
    if (isRank0()) printf("Computing distances via cross-correlation...\n");
    if (state.rowCount == 0 || T == 0) {
        // Still participate in the gather below.
    } else {
        float* corr = nullptr;
        float* distLocal = nullptr;
        CUDA_CHECK(cudaMalloc(&corr, state.rowCount * T * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&distLocal, state.rowCount * sizeof(float)));
        int threads = 256;
        size_t total = state.rowCount * T;
        size_t blocks = (total + threads - 1) / threads;
        corrKernel<<<(unsigned)blocks, threads>>>(
            g_gpu.radB, (int)n, (int)T, (int)state.rowStart, (int)state.rowCount,
            (int)state.sourceIndex, corr);
        size_t dblocks = (state.rowCount + threads - 1) / threads;
        argmaxKernel<<<(unsigned)dblocks, threads>>>(
            corr, (int)T, (int)state.rowCount, distLocal);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(corr));
        std::vector<float> localDist(state.rowCount);
        CUDA_CHECK(cudaMemcpy(localDist.data(), distLocal,
                              state.rowCount * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(distLocal));

        std::vector<int> recvCounts(g_size), recvDispls(g_size);
        for (int r = 0; r < g_size; ++r) {
            size_t s, c;
            rowPartition(n, r, g_size, s, c);
            recvCounts[r] = (int)c;
            recvDispls[r] = (int)s;
        }
        MPI_Allgatherv(localDist.data(), (int)state.rowCount, MPI_FLOAT,
                       state.distances.data(), recvCounts.data(),
                       recvDispls.data(), MPI_FLOAT, MPI_COMM_WORLD);
        return;
    }
    // rowCount==0 (or T==0): contribute zero rows to the gather.
    std::vector<int> recvCounts(g_size), recvDispls(g_size);
    for (int r = 0; r < g_size; ++r) {
        size_t s, c;
        rowPartition(n, r, g_size, s, c);
        recvCounts[r] = (int)c;
        recvDispls[r] = (int)s;
    }
    float dummy = 0.0f;
    MPI_Allgatherv(&dummy, 0, MPI_FLOAT, state.distances.data(),
                   recvCounts.data(), recvDispls.data(), MPI_FLOAT, MPI_COMM_WORLD);
}

// ============================================================================
// Validation (rank 0; Kij count reduced over ranks)
// ============================================================================

bool validateResults(const SimulationState& state, long long nonZeroKijTotal) {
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
#pragma omp parallel for reduction(+:receivedEnergy) schedule(static) if(state.numTriangles > 4096)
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

    size_t totalKij = state.numTriangles * state.numTriangles;
    printf("  Non-zero form factors: %lld/%zu (%.2f%%)\n", nonZeroKijTotal, totalKij,
           100.0f * (float)nonZeroKijTotal / static_cast<val_t>(totalKij));
    if (nonZeroKijTotal == 0) {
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
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &g_size);

    // Balanced OpenMP teams per rank (respect an explicit OMP_NUM_THREADS).
    // Use the CPU affinity actually available to this process: mpirun's
    // default binding may pin a rank to few cores, in which case a large
    // team would only add oversubscription overhead.
    if (!std::getenv("OMP_NUM_THREADS")) {
        int avail = omp_get_num_procs();
        {
            cpu_set_t cset;
            if (sched_getaffinity(0, sizeof(cset), &cset) == 0) {
                int c = CPU_COUNT(&cset);
                if (c > 0) avail = c;
            }
        }
        int want = std::max(1, avail);
        want = std::min(want, 32);
        omp_set_num_threads(want);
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
            if (isRank0()) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (isRank0()) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    int subdivisions = getSubdivisionsForTriangleCount(targetTriangles);

    if (isRank0()) {
        printf("Room Response Simulation Benchmark\n");
        printf("===================================\n");
        printf("Hybrid MPI (%d ranks) + OpenMP (%d threads/rank) + CUDA\n",
               g_size, omp_get_max_threads());
        printf("Target triangles: %d (using %d subdivisions)\n", targetTriangles, subdivisions);
        printf("Timesteps: %d\n", timesteps);
        printf("Source triangle: %d\n", sourceIdx);
        printf("Reflectivity: %.2f\n", reflectivity);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("\n");
    }

    SimulationState state;
    initializeSimulation(state, subdivisions, static_cast<size_t>(timesteps),
                         static_cast<size_t>(sourceIdx), reflectivity);

    gpuSetup(state);

    if (isRank0()) printf("\n");

    MPI_Barrier(MPI_COMM_WORLD);
    auto startPre = std::chrono::high_resolution_clock::now();
    computeTimeDelays(state);
    computeFormFactors(state);
    MPI_Barrier(MPI_COMM_WORLD);
    auto endPre = std::chrono::high_resolution_clock::now();
    auto preDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endPre - startPre).count();
    if (isRank0()) {
        printf("Precomputation time: %ld ms\n", (long)preDuration);
        printf("\n");
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto startSim = std::chrono::high_resolution_clock::now();
    runSimulation(state);
    MPI_Barrier(MPI_COMM_WORLD);
    auto endSim = std::chrono::high_resolution_clock::now();
    auto simDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endSim - startSim).count();
    if (isRank0()) {
        printf("Simulation time: %ld ms\n", (long)simDuration);
        printf("\n");
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto startDist = std::chrono::high_resolution_clock::now();
    computeDistances(state);
    MPI_Barrier(MPI_COMM_WORLD);
    auto endDist = std::chrono::high_resolution_clock::now();
    auto distDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endDist - startDist).count();
    if (isRank0()) printf("Distance computation time: %ld ms\n", (long)distDuration);

    long localPhaseTimes[3] = {preDuration, simDuration, distDuration};
    long maxPhaseTimes[3] = {0, 0, 0};
    MPI_Reduce(localPhaseTimes, maxPhaseTimes, 3, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    long totalTime = 0;
    if (isRank0()) {
        totalTime = maxPhaseTimes[0] + maxPhaseTimes[1] + maxPhaseTimes[2];
    }

    // Non-zero Kij count (local rows on host), reduced to rank 0.
    long long localNonZero = 0;
#pragma omp parallel for reduction(+:localNonZero) schedule(static) if(state.kij.size() > 65536)
    for (size_t i = 0; i < state.kij.size(); ++i) {
        if (state.kij[i] > EPSILON) ++localNonZero;
    }
    long long totalNonZero = 0;
    MPI_Reduce(&localNonZero, &totalNonZero, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    if (isRank0()) {
        size_t n = state.numTriangles;
        size_t t = state.numTimesteps;
        printf("Total computation time: %ld ms\n", totalTime);
        printf("\nPerformance:\n");
        printf("  Triangles: %zu\n", n);
        printf("  Timesteps: %zu\n", t);
        printf("  Form factor computations: %.2e\n", static_cast<double>(n * n));
        printf("  Simulation operations: %.2e\n", static_cast<double>(n * n * t));
        printf("  Distance computations: %.2e\n", static_cast<double>(n * t * t));
        printf("  Total time per triangle: %.4f ms\n", static_cast<double>(totalTime) / (double)n);
        size_t memKij = n * n * sizeof(val_t);
        size_t memTau = n * n * sizeof(int);
        size_t memRad = 2 * t * n * sizeof(val_t);
        printf("  Memory usage: %.2f MB\n", (memKij + memTau + memRad) / (1024.0 * 1024.0));
        uint64_t hash = computeHash(state);
        printf("  Result hash: %016lX\n", hash);
        printf("\n");
        if (printResults) {
            std::vector<double> distData(state.distances.begin(), state.distances.end());
            print_results(distData, "Distances");
        }
    }

    int exitCode = 0;
    if (validate && isRank0()) {
        if (!validateResults(state, totalNonZero)) exitCode = 1;
    }
    // Propagate a validation failure from rank 0 to all ranks' exit status.
    MPI_Bcast(&exitCode, 1, MPI_INT, 0, MPI_COMM_WORLD);

    gpuTeardown();
    MPI_Finalize();
    return exitCode;
}
