/**
 * Room Response Simulation Benchmark
 *
 * This is a distributed, GPU-accelerated implementation of room impulse response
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
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <cuda_runtime.h>
#include <mpi.h>
#include <omp.h>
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
constexpr val_t WAVE_SPEED = 0.5f; // Wave propagation speed (units per timestep)
constexpr val_t INV_WAVE_SPEED = 1.0f / WAVE_SPEED;
constexpr int NUM_RAYS = 16; // Number of rays for visibility sampling
constexpr val_t INV_NUM_RAYS = 1.0f / NUM_RAYS;
constexpr val_t EPSILON = 1e-6f;

// ============================================================================
// Vector and Triangle Types
// ============================================================================

struct Vec3 {
    val_t x, y, z;

    __host__ __device__ constexpr Vec3() : x(0), y(0), z(0) {}
    __host__ __device__ constexpr Vec3(val_t x, val_t y, val_t z) : x(x), y(y), z(z) {}
    __host__ __device__ explicit constexpr Vec3(val_t v) : x(v), y(v), z(v) {}

    __host__ __device__ Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    __host__ __device__ Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    __host__ __device__ Vec3 operator*(val_t s) const { return {x * s, y * s, z * s}; }
    __host__ __device__ Vec3 operator/(val_t s) const { return {x / s, y / s, z / s}; }
    __host__ __device__ Vec3 operator-() const { return {-x, -y, -z}; }

    __host__ __device__ val_t dot(const Vec3& o) const { return x * o.x + y * o.y + z * o.z; }
    __host__ __device__ Vec3 cross(const Vec3& o) const {
        return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
    }

    __host__ __device__ val_t squaredNorm() const { return x * x + y * y + z * z; }
    __host__ __device__ val_t norm() const { return std::sqrt(squaredNorm()); }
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

    __host__ __device__ Vec3 center() const { return (a + b + c) / 3.0f; }
    __host__ __device__ Vec3 normal() const { return _normal; }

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
    val_t r = boxHalfSize.x * std::abs(triNormal.x) + boxHalfSize.y * std::abs(triNormal.y) +
              boxHalfSize.z * std::abs(triNormal.z);
    if (std::abs(d) > r) return false;

    // Test 9 edge cross products
    auto testAxis = [&](const Vec3& axis) {
        val_t p0 = axis.dot(v0);
        val_t p1 = axis.dot(v1);
        val_t p2 = axis.dot(v2);
        val_t r = boxHalfSize.x * std::abs(axis.x) + boxHalfSize.y * std::abs(axis.y) +
                  boxHalfSize.z * std::abs(axis.z);
        auto [minP, maxP] = minMax3(p0, p1, p2);
        return !(minP > r || maxP < -r);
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
// Octree for Spatial Acceleration
// ============================================================================

constexpr size_t MAX_OCTREE_TRIS = 8;
constexpr val_t MAX_OCTREE_LEAF_SIZE = 0.5f;

class Octree {
  public:
    Vec3 minBound, maxBound;
    Vec3 halfExtent, center;
    std::unique_ptr<Octree> children[8];
    std::vector<size_t> triangleIndices;       // Indices into the global triangle list
    const std::vector<Triangle>* allTriangles; // Pointer to all triangles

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
        for (size_t i = 0; i < triangles.size(); ++i)
            allIndices[i] = i;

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

        // If few enough triangles or too small, make this a leaf
        if (indices.size() <= MAX_OCTREE_TRIS || (maxBound - minBound).norm() < MAX_OCTREE_LEAF_SIZE) {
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
#pragma omp task firstprivate(i, childMin, childMax) shared(childIndices) if (indices.size() >= 512)
                children[i]->buildNode(childIndices[i], childMin, childMax);
            }
        }
#pragma omp taskwait
    }
};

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
            Vec3(-1, t, 0).normalized() * radius,  Vec3(1, t, 0).normalized() * radius,
            Vec3(-1, -t, 0).normalized() * radius, Vec3(1, -t, 0).normalized() * radius,
            Vec3(0, -1, t).normalized() * radius,  Vec3(0, 1, t).normalized() * radius,
            Vec3(0, -1, -t).normalized() * radius, Vec3(0, 1, -t).normalized() * radius,
            Vec3(t, 0, -1).normalized() * radius,  Vec3(t, 0, 1).normalized() * radius,
            Vec3(-t, 0, -1).normalized() * radius, Vec3(-t, 0, 1).normalized() * radius};

        // Initial icosahedron faces (20 triangles)
        std::vector<std::array<idx_t, 3>> faces = {
            {0, 11, 5},  {0, 5, 1},  {0, 1, 7},  {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4},
            {11, 10, 2}, {10, 7, 6}, {7, 1, 8},  {3, 9, 4},  {3, 4, 2},   {3, 2, 6}, {3, 6, 8},
            {3, 8, 9},   {4, 9, 5},  {2, 4, 11}, {6, 2, 10}, {8, 6, 7},   {9, 8, 1}};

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

static void checkCuda(cudaError_t result, const char* call) {
    if (result != cudaSuccess) {
        fprintf(stderr, "%s failed: %s\n", call, cudaGetErrorString(result));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}
#define CUDA(call) checkCuda((call), #call)

template <class T> struct DeviceBuffer {
    T* data;
    explicit DeviceBuffer(size_t count) { CUDA(cudaMalloc(&data, std::max<size_t>(1, count) * sizeof(T))); }
    explicit DeviceBuffer(const std::vector<T>& src) : DeviceBuffer(src.size()) {
        CUDA(cudaMemcpy(data, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
};

// Depth-first layout. A missed box skips its entire subtree without a
// per-thread traversal stack. Leaf indices refer to the original mesh.
struct Node {
    Vec3 center, halfExtent;
    int end, first, count;
};

void flatten(const Octree& tree, std::vector<Node>& nodes, std::vector<int>& ids) {
    int pos = nodes.size();
    nodes.push_back({tree.center, tree.halfExtent, 0, int(ids.size()), int(tree.triangleIndices.size())});
    ids.insert(ids.end(), tree.triangleIndices.begin(), tree.triangleIndices.end());
    for (auto& child : tree.children)
        if (child) flatten(*child, nodes, ids);
    nodes[pos].end = nodes.size();
}

// MT19937 recurrence before tempering. The nearest dependency is 227
// words back, so each strip can be generated with SIMD instructions.
constexpr int sampleWords = NUM_RAYS * 4;
constexpr int stateWords = 624;
constexpr int strip = 208;
constexpr int chunk = 64 * strip;
class Samples {
    static constexpr int N = stateWords;
    uint32_t history[N];

  public:
    Samples() {
        history[0] = 42;
        for (unsigned i = 1; i < N; ++i)
            history[i] = 1812433253u * (history[i - 1] ^ (history[i - 1] >> 30)) + i;
    }
    void generate(uint32_t* buffer, int words) {
        memcpy(buffer, history, sizeof(history));
        for (int base = 0; base < words; base += 224) {
            int stop = std::min(base + 224, words);
#pragma omp simd
            for (int i = base; i < stop; ++i) {
                unsigned y = (buffer[i] & 0x80000000u) | (buffer[i + 1] & 0x7fffffffu);
                buffer[N + i] = buffer[i + 397] ^ (y >> 1) ^ ((0u - (y & 1)) & 0x9908b0dfu);
            }
        }
        memcpy(history, buffer + words, sizeof(history));
    }
    // Each GPU block independently expands one checkpoint. Only 624 words
    // per chunk cross the host/device link, regardless of the ray count.
    void checkpoints(uint32_t* dst, int words) {
        while (words > 0) {
            memcpy(dst, history, sizeof(history));
            dst += N;
            int length = std::min(chunk, words);
            skip(length);
            words -= length;
        }
    }
    // Jump to the first sample owned by this rank in logarithmic time.
    // For the one-word shift x, put E = x^623 + x^396. The MT twist
    // relates successive bit planes by b[k+1] = E*b[k] + a[k]*b[0]
    // (with an extra shift x at the high bit). Eliminating the planes
    // gives P = 1 + x*(E^32 + a[0]*E^31 + ... + a[30]*E).
    void jump(uint64_t words) {
        if (words < (1u << 24)) {
            skip(words);
            return;
        }
        constexpr int degree = 19937;
        std::vector<unsigned char> polynomial(degree + 1);
        polynomial[0] = 1;
        for (int power = 1; power <= 32; ++power) {
            if (power < 32 && !(0x9908b0dfu & (1u << (31 - power)))) continue;
            // Binomial terms with odd coefficients over GF(2).
            for (int j = 0; j <= power; ++j)
                if ((j & power) == j) polynomial[1 + 396 * power + 227 * j] ^= 1;
        }
        std::vector<int> terms;
        for (int i = 0; i < degree; ++i)
            if (polynomial[i]) terms.push_back(i);

        // Compute x^words modulo P by squaring and shifting.
        std::vector<unsigned char> rem(2 * degree);
        rem[1] = 1;
        for (int bit = 62 - __builtin_clzll(words); bit >= 0; --bit) {
            int shift = (words >> bit) & 1;
            std::fill(rem.begin() + degree, rem.end(), 0);
            for (int i = degree - 1; i >= 0; --i) {
                unsigned char value = rem[i];
                rem[i] = 0;
                rem[2 * i + shift] = value;
            }
            for (int i = degree - 1; i >= 0; --i)
                if (rem[degree + i])
                    for (int term : terms)
                        rem[i + term] ^= 1;
        }

        // Apply the reduced shift polynomial to consecutive MT states.
        std::vector<uint32_t> sequence(degree + N);
        generate(sequence.data(), degree);
        std::fill_n(history, N, 0u);
        for (int i = 0; i < degree; ++i) {
            if (!rem[i]) continue;
#pragma omp simd
            for (int j = 0; j < N; ++j)
                history[j] ^= sequence[i + j];
        }
    }

    void skip(uint64_t words) {
        alignas(64) uint32_t scratch[N + chunk];
        while (words) {
            int count = std::min<uint64_t>(words, chunk);
            generate(scratch, count);
            words -= count;
        }
    }
};

// The last three strips contain a complete MT state. Write the next
// strip into the fourth slot so no thread overwrites another's inputs.
__global__ void expandSamples(const uint32_t* seeds, uint32_t* output, int words) {
    __shared__ uint32_t ring[4 * strip];
    int lane = threadIdx.x;
    for (int k = lane; k < stateWords; k += strip)
        ring[k] = seeds[blockIdx.x * stateWords + k];
    int start = blockIdx.x * chunk;
    for (int base = 0; base < chunk && start + base < words; base += strip) {
        __syncthreads();
        int i = base + lane;
        unsigned y = (ring[i % (4 * strip)] & 0x80000000u) | (ring[(i + 1) % (4 * strip)] & 0x7fffffffu);
        unsigned value = ring[(i + 397) % (4 * strip)] ^ (y >> 1) ^ ((0u - (y & 1)) & 0x9908b0dfu);
        ring[(i + stateWords) % (4 * strip)] = value;
        if (start + i < words) output[start + i] = value;
    }
}

__device__ float uniform(unsigned y) {
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= y >> 18;
    return fminf(float(y) * 0x1p-32f, 0x1.fffffep-1f);
}

__device__ Vec3 randomPointInTriangle(const Triangle& t, float u, float v) {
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

__device__ val_t rayTriangleIntersect(const Vec3& orig, const Vec3& dir, const Vec3& v0, const Vec3& v1,
                                      const Vec3& v2) {
    Vec3 e1 = v1 - v0;
    Vec3 e2 = v2 - v0;
    Vec3 pvec = dir.cross(e2);
    val_t det = e1.dot(pvec);

    if (std::abs(det) < EPSILON) return -1.0f;

    val_t invDet = 1.0f / det;
    Vec3 tvec = orig - v0;
    val_t u = tvec.dot(pvec) * invDet;
    if (u < 0.0f || u > 1.0f) return -1.0f;

    Vec3 qvec = tvec.cross(e1);
    val_t v = dir.dot(qvec) * invDet;
    if (v < 0.0f || u + v > 1.0f) return -1.0f;

    return e2.dot(qvec) * invDet;
}

// ============================================================================

__device__ bool blocked(Vec3 from, Vec3 v, float length, int i, int j, const Triangle* triangles,
                        const Node* nodes, const int* ids) {
    Vec3 dir = v / length;
    Vec3 d = v * 0.5f;
    Vec3 mid = from + d;
    Vec3 ad(fabsf(d.x), fabsf(d.y), fabsf(d.z));
    for (int k = 1; k < nodes[0].end;) {
        Node node = nodes[k];
        Vec3 c = mid - node.center;
        Vec3 h = node.halfExtent;
        Vec3 cross = d.cross(c);
        if (fabsf(c.x) > h.x + ad.x || fabsf(c.y) > h.y + ad.y || fabsf(c.z) > h.z + ad.z ||
            fabsf(cross.x) > h.y * ad.z + h.z * ad.y + EPSILON ||
            fabsf(cross.y) > h.z * ad.x + h.x * ad.z + EPSILON ||
            fabsf(cross.z) > h.x * ad.y + h.y * ad.x + EPSILON) {
            k = node.end;
            continue;
        }
        for (int a = 0; a < node.count; ++a) {
            int id = ids[node.first + a];
            if (id == i || id == j) continue;
            const Triangle& t = triangles[id];
            float dist = rayTriangleIntersect(from, dir, t.a, t.b, t.c);
            if (dist > EPSILON && dist < length - EPSILON) return true;
        }
        ++k;
    }
    return false;
}

constexpr int blockSize = 128;

// One half warp traces a pair. Keep the sum in sample order, including
// the original normalization by all 16 rays for partly occluded pairs.
__global__ void formFactors(const Triangle* triangles, const float* areas, const Node* nodes, const int* ids,
                            const uint4* random, const int* offsets, int n, int first, int rows,
                            int batchStart, int pairs, float* weights, unsigned char* delays,
                            unsigned long long* count) {
    int thread = blockIdx.x * blockDim.x + threadIdx.x;
    int pair = thread / NUM_RAYS;
    int offset = pair < pairs ? offsets[pair] : -1;
    unsigned mask = __ballot_sync(0xffffffffu, offset >= 0);
    if (pair >= pairs) return;
    int lane = thread % NUM_RAYS;
    int local = batchStart + pair / n;
    int i = first + local, j = pair % n;
    Triangle a = triangles[i], b = triangles[j];
    float sum = 0;
    if (offset >= 0) {
        uint4 r = random[offset * NUM_RAYS + lane];
        Vec3 p = randomPointInTriangle(a, uniform(r.x), uniform(r.y));
        Vec3 q = randomPointInTriangle(b, uniform(r.z), uniform(r.w));
        Vec3 v = q - p;
        float sq = v.squaredNorm(), length = sqrtf(sq);
        float ci = v.dot(a.normal()) / length;
        float cj = (-v).dot(b.normal()) / length;
        float contribution = 0;
        if (sq >= EPSILON && ci > 0 && cj > 0 && !blocked(p, v, length, i, j, triangles, nodes, ids))
            contribution = (ci * cj) / (PI * sq);
#pragma unroll
        for (int k = 0; k < NUM_RAYS; ++k)
            sum += __shfl_sync(mask, contribution, k, NUM_RAYS);
    }
    if (lane == 0) {
        float kij = sum * INV_NUM_RAYS;
        // Emitter-major storage coalesces reads by adjacent receivers.
        size_t index = size_t(j) * rows + local;
        weights[index] = fminf(kij * areas[j], ONE);
        // A diameter of 20 and speed of 0.5 bound the delay by 40.
        delays[index] = int(ceilf((a.center() - b.center()).norm() * INV_WAVE_SPEED));
        if (count && kij > EPSILON) atomicAdd(count, 1ULL);
    }
}

__global__ void propagate(int n, int first, int rows, int t, int steps, int source, float rho,
                          const float* weights, const unsigned char* delays, float* history) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    float sum = 0;
    for (int j = 0; j < n; ++j) {
        size_t k = size_t(j) * rows + i;
        int delay = delays[k];
        if (delay > t || delay == 0) continue;
        float rad = history[size_t(t - delay) * n + j];
        if (rad > 0 && weights[k] > 0) sum += weights[k] * rad;
    }
    history[size_t(t) * n + first + i] = rho * sum + (first + i == source && t < steps / 2 ? ONE : ZERO);
}

__global__ void correlate(const float* history, int steps, int n, int first, int source, float* distances) {
    int i = first + blockIdx.x;
    int lane = threadIdx.x;
    __shared__ float maxima[blockSize];
    __shared__ int lags[blockSize];
    float best = 0;
    int lag = 0;
    for (int t = lane; t < steps; t += blockSize) {
        float sum = 0;
        for (int tt = t; tt < steps; ++tt)
            sum += history[size_t(tt - t) * n + source] * history[size_t(tt) * n + i];
        if (sum > best) {
            best = sum;
            lag = t;
        }
    }
    maxima[lane] = best;
    lags[lane] = lag;
    for (int stride = blockSize / 2; stride; stride /= 2) {
        __syncthreads();
        if (lane < stride) {
            int other = lane + stride;
            if (maxima[other] > maxima[lane] || (maxima[other] == maxima[lane] && lags[other] < lags[lane])) {
                maxima[lane] = maxima[other];
                lags[lane] = lags[other];
            }
        }
    }
    if (!lane) distances[blockIdx.x] = WAVE_SPEED * lags[0];
}

struct SimulationState {
    size_t numTriangles, numTimesteps, sourceIndex;
    std::vector<float> distances;
    unsigned long long nonZeroKij = 0;
    int receivedEnergy = 0;
};

struct Partition {
    int rank, size, first, rows;
    std::vector<int> counts, starts;

    explicit Partition(int n) {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        for (int p = 0; p < size; ++p) {
            starts.push_back(int64_t(n) * p / size);
            counts.push_back(int64_t(n) * (p + 1) / size - starts.back());
        }
        first = starts[rank];
        rows = counts[rank];
    }
};

struct Batch {
    cudaStream_t stream;
    uint32_t* samples;
    int* offsets;
    DeviceBuffer<uint32_t> random, seeds;
    DeviceBuffer<int> indices;
    explicit Batch(int pairs)
        : random(pairs * sampleWords), seeds(((pairs * sampleWords + chunk - 1) / chunk) * stateWords),
          indices(pairs) {
        CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA(cudaMallocHost(&samples,
                            ((pairs * sampleWords + chunk - 1) / chunk) * stateWords * sizeof(uint32_t)));
        CUDA(cudaMallocHost(&offsets, pairs * sizeof(int)));
    }
    ~Batch() {
        cudaStreamDestroy(stream);
        cudaFreeHost(samples);
        cudaFreeHost(offsets);
    }
};

void computeFormFactors(const std::vector<Triangle>& mesh, const Partition& part,
                        DeviceBuffer<float>& weights, DeviceBuffer<unsigned char>& delays,
                        SimulationState& state, bool validate) {
    int n = mesh.size();
    std::vector<Node> nodes;
    std::vector<int> ids;
    Octree tree;
    tree.build(mesh);
    flatten(tree, nodes, ids);
    std::vector<float> areas(n);
    std::vector<uint64_t> prefix(part.rows + 1);
    auto active = [&](int row, int j) {
        int i = part.first + row;
        return i != j && mesh[i].normal().dot(mesh[j].normal()) <= 0.99f;
    };
#pragma omp parallel for
    for (int i = 0; i < n; ++i)
        areas[i] = mesh[i].area();
#pragma omp parallel for
    for (int row = 0; row < part.rows; ++row) {
        int count = 0;
        for (int j = 0; j < n; ++j)
            count += active(row, j);
        prefix[row + 1] = count;
    }
    for (int i = 0; i < part.rows; ++i)
        prefix[i + 1] += prefix[i];
    uint64_t previous = 0;
    MPI_Exscan(&prefix.back(), &previous, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    Samples rng;
    if (part.rank) rng.jump(previous * sampleWords);

    DeviceBuffer<Triangle> triangles(mesh);
    DeviceBuffer<float> area(areas);
    DeviceBuffer<Node> boxes(nodes);
    DeviceBuffer<int> indices(ids);
    DeviceBuffer<unsigned long long> counter(1);
    CUDA(cudaMemset(counter.data, 0, sizeof(unsigned long long)));
    CUDA(cudaDeviceSynchronize());

    // Overlap host sampling and PCIe transfers with traversal of the previous batch.
    int batchRows = std::max(1, std::min(part.rows, 131072 / n));
    Batch batches[] = {Batch(batchRows * n), Batch(batchRows * n)};
    for (int start = 0; start < part.rows; start += batchRows) {
        auto& b = batches[(start / batchRows) % 2];
        CUDA(cudaStreamSynchronize(b.stream));
        int end = std::min(part.rows, start + batchRows);
        int pairs = (end - start) * n;
#pragma omp parallel for
        for (int row = start; row < end; ++row) {
            int index = prefix[row] - prefix[start];
            for (int j = 0; j < n; ++j)
                b.offsets[(row - start) * n + j] = active(row, j) ? index++ : -1;
        }
        int words = (prefix[end] - prefix[start]) * sampleWords;
        int blocks = (words + chunk - 1) / chunk;
        rng.checkpoints(b.samples, words);
        if (blocks) {
            CUDA(cudaMemcpyAsync(b.seeds.data, b.samples, blocks * stateWords * sizeof(uint32_t),
                                 cudaMemcpyHostToDevice, b.stream));
            expandSamples<<<blocks, strip, 0, b.stream>>>(b.seeds.data, b.random.data, words);
            CUDA(cudaGetLastError());
        }
        CUDA(cudaMemcpyAsync(b.indices.data, b.offsets, pairs * sizeof(int), cudaMemcpyHostToDevice,
                             b.stream));
        formFactors<<<(pairs * NUM_RAYS + blockSize - 1) / blockSize, blockSize, 0, b.stream>>>(
            triangles.data, area.data, boxes.data, indices.data, reinterpret_cast<uint4*>(b.random.data),
            b.indices.data, n, part.first, part.rows, start, pairs, weights.data, delays.data,
            validate ? counter.data : nullptr);
        CUDA(cudaGetLastError());
    }
    CUDA(cudaDeviceSynchronize());
    if (validate) {
        unsigned long long local;
        CUDA(cudaMemcpy(&local, counter.data, sizeof(local), cudaMemcpyDeviceToHost));
        MPI_Reduce(&local, &state.nonZeroKij, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    }
}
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
    int receivedEnergy = state.receivedEnergy;
    printf("  Triangles receiving energy: %d/%zu\n", receivedEnergy, state.numTriangles);

    if (receivedEnergy == 0) {
        printf("  ERROR: No triangles received energy - simulation failed\n");
        return false;
    }

    // Check Kij matrix (should have some non-zero entries)
    auto nonZeroKij = state.nonZeroKij;
    printf("  Non-zero form factors: %llu/%zu (%.2f%%)\n", nonZeroKij,
           state.numTriangles * state.numTriangles,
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
        uint32_t bits;
        memcpy(&bits, &state.distances[i], sizeof(bits));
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
            if (!rank) printUsage(argv[0]);
            return 0;
        } else {
            if (!rank) printf("Unknown option: %s\n", argv[i]);
            if (!rank) printUsage(argv[0]);
            return 1;
        }
    }

    int subdivisions = getSubdivisionsForTriangleCount(targetTriangles);

    if (!rank) {
        printf("Room Response Simulation Benchmark\n");
        printf("===================================\n");
        printf("Target triangles: %d (using %d subdivisions)\n", targetTriangles, subdivisions);
        printf("Timesteps: %d\n", timesteps);
        printf("Source triangle: %d\n", sourceIdx);
        printf("Reflectivity: %.2f\n", reflectivity);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("\n");
    }
    if (timesteps < 0) return 1;
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int localRank, devices;
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_free(&node);
    CUDA(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "Room simulation requires a CUDA device.\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CUDA(cudaSetDevice(localRank % devices));
    IcosphereMesh mesh(subdivisions, 10.0f);
    int width = mesh.triangles.size();
    Partition part(width);
    int source = size_t(sourceIdx) % width;
    SimulationState state{size_t(width), size_t(timesteps), size_t(source), std::vector<float>(width)};
    if (!getenv("OMP_NUM_THREADS")) omp_set_num_threads(std::min(8, omp_get_max_threads()));
    DeviceBuffer<float> weights(size_t(part.rows) * width);
    DeviceBuffer<unsigned char> delays(size_t(part.rows) * width);
    DeviceBuffer<float> history(size_t(timesteps) * width);
    DeviceBuffer<float> result(part.rows);
    float* staging = nullptr;
    if (part.size > 1 || validate) CUDA(cudaMallocHost(&staging, width * sizeof(float)));

    if (!rank)
        printf("Generated icosphere mesh with %d triangles\nComputing time delays and form factors...\n",
               width);
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    computeFormFactors(mesh.triangles, part, weights, delays, state, validate);
    MPI_Barrier(MPI_COMM_WORLD);
    double pre = MPI_Wtime();
    if (!rank) printf("Running wave propagation simulation...\n");
    std::vector<unsigned char> received(width);
    for (int step = 0; step < timesteps; ++step) {
        float* current = history.data + size_t(step) * width;
        if (part.rows) {
            propagate<<<(part.rows + blockSize - 1) / blockSize, blockSize>>>(
                width, part.first, part.rows, step, timesteps, source, reflectivity, weights.data,
                delays.data, history.data);
            CUDA(cudaGetLastError());
        }
        // Every non-self delay is positive. Only the newly completed time
        // slice must be exchanged, even with non-CUDA-aware MPI.
        if (part.size > 1 || validate) {
            CUDA(cudaMemcpy(staging + part.first, current + part.first, part.rows * sizeof(float),
                            cudaMemcpyDeviceToHost));
            if (part.size > 1) {
                MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_FLOAT, staging, part.counts.data(), part.starts.data(),
                               MPI_FLOAT, MPI_COMM_WORLD);
                CUDA(cudaMemcpy(current, staging, width * sizeof(float), cudaMemcpyHostToDevice));
            }
            if (validate && !rank)
                for (int j = 0; j < width; ++j)
                    received[j] |= staging[j] > EPSILON;
        }
    }
    CUDA(cudaDeviceSynchronize());
    double sim = MPI_Wtime();
    if (!rank) printf("Computing distances via cross-correlation...\n");
    if (part.rows) {
        correlate<<<part.rows, blockSize>>>(history.data, timesteps, width, part.first, source, result.data);
        CUDA(cudaGetLastError());
        CUDA(cudaMemcpy(state.distances.data() + part.first, result.data, part.rows * sizeof(float),
                        cudaMemcpyDeviceToHost));
    }
    MPI_Gatherv(rank ? state.distances.data() + part.first : MPI_IN_PLACE, part.rows, MPI_FLOAT,
                state.distances.data(), part.counts.data(), part.starts.data(), MPI_FLOAT, 0, MPI_COMM_WORLD);
    double dist = MPI_Wtime();
    double localElapsed = dist - start, maxElapsed = 0.0;
    MPI_Reduce(&localElapsed, &maxElapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (staging) CUDA(cudaFreeHost(staging));
    if (rank) return 0;
    state.receivedEnergy = std::count(received.begin(), received.end(), 1);
    long preDuration = (pre - start) * 1000, simDuration = (sim - pre) * 1000,
         distDuration = (dist - sim) * 1000;
    printf("Precomputation time: %ld ms\nSimulation time: %ld ms\nDistance computation time: %ld ms\n",
           preDuration, simDuration, distDuration);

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

    // Persistent matrix and radiosity storage on the largest rank.
    size_t totalMem =
        size_t(part.counts.back()) * n * (sizeof(float) + sizeof(unsigned char)) + t * n * sizeof(float);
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

int main(int argc, char** argv) {
    int provided, rank;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int status = benchmark(argc, argv, rank);
    MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return status;
}
