/**
 * Room Response Simulation Benchmark
 * 
 * This is a distributed GPU implementation of room impulse response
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
#include <bitset>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>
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
    __host__ __device__ Vec3 normalized() const {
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
// Distributed execution and device storage
// ============================================================================

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA failure: %s\n", cudaGetErrorString(status));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

template<class T>
struct Device {
    T* data = nullptr;
    explicit Device(size_t n) {
        if (n) check(cudaMalloc(&data, n * sizeof(T)));
    }
    explicit Device(const std::vector<T>& v) : Device(v.size()) {
        check(cudaMemcpy(data, v.data(), v.size()*sizeof(T), cudaMemcpyHostToDevice));
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { cudaFree(data); }
};

struct Partition {
    int rank, size, first, rows;
    std::vector<int> counts, offsets;

    explicit Partition(int n) {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        for (int p = 0; p < size; ++p) {
            offsets.push_back(int(int64_t(n)*p/size));
            counts.push_back(int(int64_t(n)*(p+1)/size) - offsets.back());
        }
        first = offsets[rank];
        rows = counts[rank];
    }
};

// Depth-first layout. A missed box skips the entire subtree without
// a per-thread traversal stack.
struct Node {
    Vec3 center, half;
    int next, begin, end;
};

void flatten(const Octree& tree, std::vector<Node>& nodes, std::vector<int>& ids) {
    int index = nodes.size();
    int begin = ids.size();
    ids.insert(ids.end(), tree.triangleIndices.begin(), tree.triangleIndices.end());
    nodes.push_back({tree.center, tree.halfExtent, 0, begin, int(ids.size())});
    for (const auto& child : tree.children)
        if (child) flatten(*child, nodes, ids);
    nodes[index].next = nodes.size();
}

struct Scene {
    const Triangle* tris;
    const Node* nodes;
    const int* ids;
    int count;
};

__device__ bool blocked(Scene scene, Vec3 from, Vec3 v, float len, int i, int j) {
    Vec3 dir = v / len;
    Vec3 d = v * 0.5f, mid = from + d;
    Vec3 ad(fabsf(d.x), fabsf(d.y), fabsf(d.z));
    for (int k = 1; k < scene.count;) {
        Node node = scene.nodes[k];
        Vec3 c = mid - node.center, h = node.half;
        if (fabsf(c.x) > h.x + ad.x || fabsf(c.y) > h.y + ad.y ||
            fabsf(c.z) > h.z + ad.z ||
            fabsf(d.y*c.z - d.z*c.y) > h.y*ad.z + h.z*ad.y + EPSILON ||
            fabsf(d.z*c.x - d.x*c.z) > h.z*ad.x + h.x*ad.z + EPSILON ||
            fabsf(d.x*c.y - d.y*c.x) > h.x*ad.y + h.y*ad.x + EPSILON) {
            k = node.next;
            continue;
        }
        ++k;
        for (int a = node.begin; a < node.end; ++a) {
            int id = scene.ids[a];
            if (id == i || id == j) continue;
            const Triangle& tri = scene.tris[id];
            Vec3 e1 = tri.b - tri.a, e2 = tri.c - tri.a;
            Vec3 p = dir.cross(e2);
            float det = e1.dot(p);
            if (fabsf(det) < EPSILON) continue;
            float inv = 1.0f / det;
            Vec3 t = from - tri.a;
            float u = t.dot(p) * inv;
            if (u < 0 || u > 1) continue;
            Vec3 q = t.cross(e1);
            float w = dir.dot(q) * inv;
            if (w < 0 || u + w > 1) continue;
            float dist = e2.dot(q) * inv;
            if (dist > EPSILON && dist < len - EPSILON) return true;
        }
    }
    return false;
}

// MT19937 recurrence. Split the twist at the wrap point so each loop
// is vectorizable. Only checkpoints cross the PCIe bus.
constexpr int MT = 624;
constexpr int PAIRS_PER_SEED = 312; // 32 twists of 624 words / 64 words per pair
using Word = uint32_t;
__host__ __device__ inline Word twist(Word a, Word b, Word c) {
    Word y = (a & 0x80000000u) | (b & 0x7fffffffu);
    return c ^ (y >> 1) ^ ((0u - (y & 1u)) & 0x9908b0dfu);
}

struct Generator {
    alignas(64) Word x[MT];
    Generator() {
        x[0] = 42;
        for (int i = 1; i < MT; ++i)
            x[i] = 1812433253u * (x[i-1] ^ (x[i-1] >> 30)) + i;
    }
    void advance(size_t blocks) {
        while (blocks--) {
            #pragma omp simd
            for (int i = 0; i < 227; ++i)
                x[i] = twist(x[i], x[i+1], x[i+397]);
            // Each iteration depends only on words at least 227 steps back.
            #pragma omp simd safelen(16)
            for (int i = 227; i < 623; ++i)
                x[i] = twist(x[i], x[i+1], x[i-227]);
            x[623] = twist(x[623], x[0], x[396]);
        }
    }
    // Skip whole twists without iterating over all earlier MPI ranks' samples.
    // For the MT19937 recurrence, let z advance one word and Q=z^623+z^396.
    // Bit planes 0..29 obey x[b+1]=Q*x[b]+a[b]*x[0] over GF(2).
    // The top two obey x[31]=z*(Q*x[30]+a[30]*x[0]), Q*x[31]=x[0].
    // Eliminating the planes gives the sparse degree-19937 polynomial below.
    void skipBlocks(uint64_t blocks) {
        if (blocks < 32768) {
            advance(blocks);
            return;
        }
        constexpr int degree = 19937;
        std::bitset<degree+1> poly(1);
        for (int bit = 0; bit <= 30; ++bit) {
            poly = (poly << 623) ^ (poly << 396);
            poly[0] = (0x9908b0dfu >> bit) & 1;
        }
        poly = (poly << 624) ^ (poly << 397);
        poly[0] = true;
        std::vector<int> terms;
        for (int i = 0; i < degree; ++i)
            if (poly[i]) terms.push_back(i);

        // Compute z^distance modulo the polynomial by repeated squaring.
        // Its second highest term is over 64 positions below the leading
        // term, so a group of 64 high coefficients can be reduced together.
        advance(1); // discard the unused low bits of the initial seed
        uint64_t distance = (blocks-1)*MT;
        constexpr int words = (degree+63)/64;
        std::array<uint64_t, words> power{};
        power[0] = 1;
        for (int bit = 63 - __builtin_clzll(distance); bit >= 0; --bit) {
            std::array<uint64_t, 2*words+2> square{};
            for (int i = 0; i < degree; ++i) {
                if ((power[i/64] >> (i%64)) & 1) {
                    int pos = 2*i + ((distance >> bit) & 1);
                    square[pos/64] |= uint64_t(1) << (pos%64);
                }
            }
            for (int w = words-1; w >= 0; --w) {
                int top = degree/64 + w;
                uint64_t high = (square[top] >> (degree%64)) |
                                (square[top+1] << (64-degree%64));
                if (!high) continue;
                for (int term : terms) {
                    int k = w + term/64, shift = term%64;
                    square[k] ^= high << shift;
                    if (shift) square[k+1] ^= high >> (64-shift);
                }
            }
            std::copy_n(square.begin(), words, power.begin());
            power.back() &= (uint64_t(1) << (degree%64))-1;
        }
        // Apply the jump polynomial to consecutive windows of the stream.
        std::vector<Word> stream(degree+MT);
        std::copy_n(x, MT, stream.begin());
        for (int i = 0; i < degree; ++i)
            stream[i+MT] = twist(stream[i], stream[i+1], stream[i+397]);
        std::fill_n(x, MT, 0u);
        for (int i = 0; i < degree; ++i) {
            if ((power[i/64] >> (i%64)) & 1) {
                #pragma omp simd
                for (int j = 0; j < MT; ++j) x[j] ^= stream[i+j];
            }
        }
    }

};

__global__ void samples(const Word* seeds, float* random) {
    __shared__ Word x[MT];
    int lane = threadIdx.x;
    for (int i = lane; i < MT; i += 208)
        x[i] = seeds[blockIdx.x * MT + i];
    __syncthreads();
    // In a circular buffer, 208 consecutive new words are independent.
    for (int base = 0; base < PAIRS_PER_SEED * 64; base += 208) {
        int i = (base % MT) + lane;
        Word y = twist(x[i], x[(i+1)%MT], x[(i+397)%MT]);
        __syncthreads();
        x[i] = y;
        __syncthreads();
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        y ^= y >> 18;
        random[blockIdx.x * PAIRS_PER_SEED * 64 + base + lane] =
            fminf(float(y) * 0x1p-32f, 0x1.fffffep-1f);
    }
}

__device__ Vec3 point(const Triangle& t, float u, float v) {
    if (u + v > 1) { u = 1 - u; v = 1 - v; }
    return t.a + (t.b - t.a) * u + (t.c - t.a) * v;
}

__global__ void factors(Scene scene, const int* pairs, const float4* random,
                        int count, int first, int n, int rows, const float* areas,
                        float* weights, unsigned char* delays, unsigned long long* nonzero, int* shortest) {
    int thread = blockIdx.x * blockDim.x + threadIdx.x;
    int pair = thread / NUM_RAYS;
    int lane = thread % NUM_RAYS;
    if (pair >= count) return;
    int i = first + pairs[pair] / n, j = pairs[pair] % n;
    const Triangle& a = scene.tris[i];
    const Triangle& b = scene.tris[j];
    float4 r = random[thread];
    Vec3 p = point(a, r.x, r.y);
    Vec3 v = point(b, r.z, r.w) - p;
    float d2 = v.squaredNorm(), len = sqrtf(d2);
    float ci = v.dot(a._normal), cj = (-v).dot(b._normal);
    float term = 0;
    if (d2 >= EPSILON && ci > 0 && cj > 0 && !blocked(scene, p, v, len, i, j))
        term = ((ci / len) * (cj / len)) / (PI * d2);

    // Keep the original accumulation order even when rays finish out of order.
    float kij = 0;
    unsigned mask = 0xffffu << (threadIdx.x & 16);
    #pragma unroll
    for (int k = 0; k < NUM_RAYS; ++k)
        kij += __shfl_sync(mask, term, k, NUM_RAYS);
    if (!lane) {
        kij *= INV_NUM_RAYS;
        int delay = int(ceilf((a.center() - b.center()).norm() * INV_WAVE_SPEED));
        // Transpose for coalesced receiver reads during propagation.
        size_t pos = size_t(j)*rows + i - first;
        weights[pos] = fminf(kij * areas[j], ONE);
        delays[pos] = kij > 0 ? delay : 0;
        if (kij > EPSILON) atomicAdd(nonzero, 1ULL);
        if (kij > 0) atomicMin(shortest, delay);
    }
}

struct SimulationState {
    size_t numTriangles, numTimesteps, sourceIndex;
    std::vector<float> distances;
    uint64_t nonZeroKij = 0;
    int receivedEnergy = 0;
};

struct Solver {
    int n, steps, source, minDelay = 1;
    float rho;
    Partition part;
    Device<float> weights, history;
    Device<unsigned char> delays;

    Solver(int n, int steps, int source, float rho)
        : n(n), steps(steps), source(source), rho(rho), part(n),
          weights(size_t(n)*part.rows), history(size_t(n)*steps),
          delays(size_t(n)*part.rows) {}

    void precompute(const std::vector<Triangle>& tris, const Octree& tree,
                    SimulationState& state) {
        std::vector<Node> nodes;
        std::vector<int> ids;
        flatten(tree, nodes, ids);
        Device<Node> boxes(nodes);
        Device<int> indices(ids);
        Device<Triangle> mesh(tris);
        Scene scene{mesh.data, boxes.data, indices.data, int(nodes.size())};
        std::vector<float> areas(n);
        std::vector<uint64_t> offsets(part.rows+1);
        auto active = [&](int row, int j) {
            int i = row + part.first;
            return i != j && tris[i]._normal.dot(tris[j]._normal) <= 0.99f;
        };
        // Limit team startup overhead for small rows and repeated batches.
        int threads = std::min({omp_get_max_threads(), 8, std::max(1, part.rows)});
        #pragma omp parallel for num_threads(threads)
        for (int i = 0; i < n; ++i) areas[i] = tris[i].area();
        #pragma omp parallel for num_threads(threads)
        for (int row = 0; row < part.rows; ++row) {
            int count = 0;
            for (int j = 0; j < n; ++j) count += active(row, j);
            offsets[row+1] = count;
        }
        for (int row = 0; row < part.rows; ++row) offsets[row+1] += offsets[row];

        uint64_t preceding = 0;
        MPI_Exscan(&offsets.back(), &preceding, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
        if (!part.rank) preceding = 0;
        Generator rng;
        rng.skipBlocks(preceding * 64 / MT);
        int skip = preceding * 64 % MT;
        Device<float> deviceAreas(areas);
        Device<unsigned long long> nonzero(std::vector<unsigned long long>{0});
        Device<int> shortest(std::vector<int>{41});
        int batchRows = std::max(1, std::min(part.rows, 262144/n));
        int capacity = batchRows*n;
        // The first checkpoint may begin up to MT-1 words before this batch.
        int blocks = (capacity*64 + MT-1 + PAIRS_PER_SEED*64-1) / (PAIRS_PER_SEED*64);
        Device<Word> seeds(blocks*MT);
        Device<float> random(blocks*PAIRS_PER_SEED*64);
        Device<int> pairs(capacity);
        std::vector<Word> checkpoints(blocks*MT);
        std::vector<int> compact(capacity);
        if (part.rows) {
            check(cudaMemset(weights.data, 0, size_t(n)*part.rows*sizeof(float)));
            check(cudaMemset(delays.data, 0, size_t(n)*part.rows));
        }
        for (int start = 0; start < part.rows; start += batchRows) {
            int end = std::min(part.rows, start+batchRows);
            int count = offsets[end] - offsets[start];
            #pragma omp parallel for num_threads(threads)
            for (int row = start; row < end; ++row) {
                int out = offsets[row] - offsets[start];
                for (int j = 0; j < n; ++j)
                    if (active(row,j)) compact[out++] = (row-start)*n + j;
            }
            if (!count) continue;
            int words = skip + count*64;
            int numSeeds = (words + PAIRS_PER_SEED*64-1)/(PAIRS_PER_SEED*64);
            for (int b = 0; b < numSeeds; ++b) {
                memcpy(checkpoints.data()+b*MT, rng.x, sizeof(rng.x));
                rng.advance(std::min(32, words/MT - b*32));
            }
            check(cudaMemcpy(seeds.data, checkpoints.data(), numSeeds*MT*sizeof(Word),
                             cudaMemcpyHostToDevice));
            check(cudaMemcpy(pairs.data, compact.data(), count*sizeof(int), cudaMemcpyHostToDevice));
            samples<<<numSeeds,208>>>(seeds.data, random.data);
            factors<<<(count+7)/8,128>>>(scene, pairs.data,
                reinterpret_cast<float4*>(random.data + skip), count, part.first+start,
                n, part.rows, deviceAreas.data, weights.data+start, delays.data+start, nonzero.data, shortest.data);
            check(cudaGetLastError());
            skip = words % MT;
        }
        uint64_t local;
        int delay;
        check(cudaMemcpy(&local, nonzero.data, sizeof(local), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(&delay, shortest.data, sizeof(delay), cudaMemcpyDeviceToHost));
        MPI_Reduce(&local, &state.nonZeroKij, 1, MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Allreduce(&delay, &minDelay, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        minDelay = std::max(minDelay, 1);
    }
    void propagate();
    void distances(SimulationState& state);
};

// Each receiver walks emitters in index order. Timesteps less than the
// minimum active delay apart have no dependencies on each other.
__global__ void wave(const float* weights, const unsigned char* delays,
                     const float* history, float* output, int n, int rows,
                     int first, int time, int source, int duration, float rho, bool distributed) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    int t = time + blockIdx.y;
    float sum = 0;
    // Issue several independent history loads before the ordered sum.
    // Every icosphere has 20*4^level emitters, a multiple of four.
    for (int j = 0; j < n; j += 4) {
        float rad[4], weight[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            size_t pos = size_t(j+k)*rows + row;
            int delay = delays[pos];
            weight[k] = weights[pos];
            rad[k] = delay && delay <= t ? history[size_t(t-delay)*n + j+k] : 0;
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k)
            if (rad[k] > 0) sum += weight[k] * rad[k];
    }
    int index = distributed ? row*gridDim.y + blockIdx.y : blockIdx.y*rows + row;
    output[index] = rho * sum + float(row+first == source && t < duration);
}

__global__ void unpack(const float* packed, float* history, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n) history[blockIdx.y*n + row] = packed[row*gridDim.y + blockIdx.y];
}

void Solver::propagate() {
    int rows = part.rows;
    Device<float> local(part.size > 1 ? n*minDelay : 0);
    std::vector<int> counts(part.size), offsets(part.size);
    float* buffer = nullptr;
    if (part.size > 1)
        check(cudaMallocHost(&buffer, size_t(n)*minDelay*sizeof(float)));
    for (int t = 0; t < steps; t += minDelay) {
        int batch = std::min(minDelay, steps-t);
        float* dest = history.data + size_t(t)*n;
        if (rows) {
            wave<<<dim3((rows+127)/128,batch),128>>>(weights.data, delays.data,
                history.data, part.size == 1 ? dest : local.data, n, rows,
                part.first, t, source, steps/2, rho, part.size > 1);
            check(cudaGetLastError());
        }
        if (part.size > 1) {
            // Pack all independent timesteps into one collective. The pinned
            // staging buffer also works with MPI builds without CUDA support.
            for (int p = 0; p < part.size; ++p) {
                counts[p] = part.counts[p]*batch;
                offsets[p] = part.offsets[p]*batch;
            }
            if (rows) check(cudaMemcpy(buffer+part.first*batch, local.data,
                rows*batch*sizeof(float), cudaMemcpyDeviceToHost));
            MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_FLOAT, buffer, counts.data(),
                           offsets.data(), MPI_FLOAT, MPI_COMM_WORLD);
            check(cudaMemcpy(local.data, buffer, size_t(batch)*n*sizeof(float), cudaMemcpyHostToDevice));
            unpack<<<dim3((n+255)/256, batch),256>>>(local.data, dest, n);
            check(cudaGetLastError());
        }
    }
    check(cudaDeviceSynchronize());
    if (buffer) check(cudaFreeHost(buffer));
}

__global__ void correlate(const float* history, int n, int steps, int source,
                          int first, int rows, float* distances, int* received) {
    int lane = threadIdx.x % 32;
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= rows) return;
    float best = 0;
    int lag = 0;
    bool energy = false;
    for (int t = lane; t < steps; t += 32) {
        float sum = 0;
        for (int k = t; k < steps; ++k) {
            float value = history[size_t(k)*n + first+i];
            sum += history[size_t(k-t)*n + source] * value;
            if (t == 0 && value > EPSILON) energy = true;
        }
        if (sum > best) { best = sum; lag = t; }
    }
    // Each lane checks a subset of lags. Ties go to the earliest lag.
    for (int delta = 16; delta; delta /= 2) {
        float other = __shfl_down_sync(0xffffffffu, best, delta);
        int index = __shfl_down_sync(0xffffffffu, lag, delta);
        if (other > best || (other == best && index < lag)) {
            best = other;
            lag = index;
        }
    }
    if (lane) return;
    distances[i] = WAVE_SPEED * lag;
    if (energy) atomicAdd(received, 1);
}

void Solver::distances(SimulationState& state) {
    Device<float> result(part.rows);
    Device<int> received(std::vector<int>{0});
    std::vector<float> local(part.rows);
    if (part.rows) {
        correlate<<<(part.rows+3)/4,128>>>(history.data, n, steps, source,
            part.first, part.rows, result.data, received.data);
        check(cudaMemcpy(local.data(), result.data, part.rows*sizeof(float), cudaMemcpyDeviceToHost));
    }
    int energy;
    check(cudaMemcpy(&energy, received.data, sizeof(int), cudaMemcpyDeviceToHost));
    MPI_Reduce(&energy, &state.receivedEnergy, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    if (!part.rank) state.distances.resize(n);
    MPI_Gatherv(local.data(), part.rows, MPI_FLOAT, state.distances.data(),
                part.counts.data(), part.offsets.data(), MPI_FLOAT, 0, MPI_COMM_WORLD);
}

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
    uint64_t nonZeroKij = state.nonZeroKij;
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

int run(int argc, char** argv, int rank) {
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
    check(cudaGetDeviceCount(&devices));
    if (!devices) check(cudaErrorNoDevice);
    check(cudaSetDevice(localRank % devices));

    IcosphereMesh mesh(subdivisions, 10.0f);
    SimulationState state{};
    state.numTriangles = mesh.triangles.size();
    state.numTimesteps = timesteps;
    state.sourceIndex = size_t(sourceIdx) % state.numTriangles;
    if (!rank) printf("Generated icosphere mesh with %zu triangles\nBuilding octree...\n", state.numTriangles);
    Octree tree;
    tree.build(mesh.triangles);
    Solver solver(state.numTriangles, timesteps, state.sourceIndex, reflectivity);
    MPI_Barrier(MPI_COMM_WORLD);

    // Precomputation
    auto startPre = std::chrono::high_resolution_clock::now();

    solver.precompute(mesh.triangles, tree, state);

    auto endPre = std::chrono::high_resolution_clock::now();
    auto preDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endPre - startPre).count();

    if (!rank) printf("Precomputation time: %ld ms\n", preDuration);

    // Simulation
    auto startSim = std::chrono::high_resolution_clock::now();

    solver.propagate();

    auto endSim = std::chrono::high_resolution_clock::now();
    auto simDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endSim - startSim).count();

    if (!rank) printf("Simulation time: %ld ms\n", simDuration);

    // Distance computation
    auto startDist = std::chrono::high_resolution_clock::now();

    solver.distances(state);

    auto endDist = std::chrono::high_resolution_clock::now();
    long localTime = std::chrono::duration_cast<std::chrono::milliseconds>(endDist - startPre).count();
    long totalTime = 0;
    MPI_Reduce(&localTime, &totalTime, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank) return 0;
    auto distDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endDist - startDist).count();

    printf("Distance computation time: %ld ms\n", distDuration);
    printf("\n");

    // Total time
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
    size_t memTau = n * n * sizeof(unsigned char);
    size_t memRad = t * n * sizeof(val_t);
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

int main(int argc, char** argv) {
    int provided, rank;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int status = run(argc, argv, rank);
    MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return status;
}
