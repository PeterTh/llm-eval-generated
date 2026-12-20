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
#include <chrono>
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

        // Subtrees write to distinct slots.
        #pragma omp parallel for if(indices.size() > 320 && !omp_in_parallel()) num_threads(std::min(8, omp_get_max_threads()))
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
// Distributed execution and CUDA storage
// ============================================================================

int rankId, ranks;
#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "Rank %d, line %d: %s\n", rankId, __LINE__, cudaGetErrorString(err)); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while (0)

template<class T>
struct DeviceArray {
    T* data = nullptr;
    DeviceArray() = default;
    explicit DeviceArray(size_t n) { allocate(n); }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    ~DeviceArray() { cudaFree(data); }

    void allocate(size_t n) {
        CUDA_CHECK(cudaMalloc(&data, std::max(n, size_t(1)) * sizeof(T)));
    }
    void upload(const T* src, size_t n) {
        CUDA_CHECK(cudaMemcpy(data, src, n * sizeof(T), cudaMemcpyHostToDevice));
    }
};

// Depth-first layout. A missed box skips its entire subtree without a
// per-thread traversal stack. Internal nodes have an empty index range.
struct Node {
    Vec3 center;
    float halfSize;
    int next, begin, end;
};

void flatten(const Octree& tree, std::vector<Node>& nodes, std::vector<int>& indices) {
    int pos = nodes.size(), begin = indices.size();
    indices.insert(indices.end(), tree.triangleIndices.begin(), tree.triangleIndices.end());
    nodes.push_back({tree.center, tree.halfExtent.x, 0, begin, int(indices.size())});
    for (const auto& child : tree.children)
        if (child) flatten(*child, nodes, indices);
    nodes[pos].next = nodes.size();
}

__device__ bool intersects(const Node& box, Vec3 mid, Vec3 d, Vec3 ad) {
    Vec3 c = mid - box.center;
    float h = box.halfSize; // The generated icosphere has cubic bounds.
    if (fabsf(c.x) > h + ad.x || fabsf(c.y) > h + ad.y || fabsf(c.z) > h + ad.z)
        return false;
    Vec3 cross = d.cross(c);
    return fabsf(cross.x) <= h * ad.z + h * ad.y + EPSILON &&
           fabsf(cross.y) <= h * ad.x + h * ad.z + EPSILON &&
           fabsf(cross.z) <= h * ad.y + h * ad.x + EPSILON;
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

__device__ val_t rayTriangleIntersect(const Vec3& orig, const Vec3& dir,
                            const Vec3& v0, const Vec3& v1, const Vec3& v2) {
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


__device__ bool blocked(Vec3 from, Vec3 v, float len, int i, int j,
                        const Triangle* tris, const Node* nodes, const int* indices) {
    Vec3 d = v * 0.5f, mid = from + d, dir = v / len;
    Vec3 ad(fabsf(d.x), fabsf(d.y), fabsf(d.z));
    for (int k = 0; k < nodes[0].next;) {
        Node node = nodes[k];
        if (k && !intersects(node, mid, d, ad)) {
            k = node.next;
            continue;
        }
        for (int p = node.begin; p < node.end; ++p) {
            int idx = indices[p];
            if (idx == i || idx == j) continue;
            const Triangle& tri = tris[idx];
            float dist = rayTriangleIntersect(from, dir, tri.a, tri.b, tri.c);
            if (dist > EPSILON && dist < len - EPSILON) return true;
        }
        ++k;
    }
    return false;
}

// MT19937 checkpoints let independent GPU blocks reproduce the sequential
// stream. Each twist yields 624 words, each surviving pair consumes 64.
constexpr int MT = 624, STRIDE = 397, TWISTS = 32;
constexpr int PAIRS = MT * TWISTS / (4 * NUM_RAYS);
using Checkpoint = std::array<unsigned, MT>;

__host__ __device__ inline unsigned twist(unsigned a, unsigned b, unsigned c) {
    unsigned y = (a & 0x80000000u) | (b & 0x7fffffffu);
    return c ^ (y >> 1) ^ ((0u - (y & 1u)) & 0x9908b0dfu);
}

void advance(Checkpoint& x) {
    for (int k = 0; k < TWISTS; ++k) {
        #pragma omp simd
        for (int i = 0; i < MT - STRIDE; ++i)
            x[i] = twist(x[i], x[i+1], x[i+STRIDE]);
        // The wrapped part depends on words just generated, 227 apart.
        for (int base = MT - STRIDE; base < MT - 1; base += MT - STRIDE) {
            int end = std::min(base + MT - STRIDE, MT - 1);
            #pragma omp simd
            for (int i = base; i < end; ++i)
                x[i] = twist(x[i], x[i+1], x[i+STRIDE-MT]);
        }
        x[MT-1] = twist(x[MT-1], x[0], x[STRIDE-1]);
    }
}


// Jump directly to a rank's first MT19937 checkpoint. Advancing through
// all preceding ranks' draws would give the last rank O(N^2) serial work.
// With z denoting a one-word shift and v = z^624 + z^397, eliminating
// the 32 bits of the twist recurrence gives the sparse polynomial
// (v^32 + sum_b a_b v^(31-b) z^min(b+1,31)) / z^31, a = 0x9908b0df.
// Compute z^words modulo that polynomial, then apply it to the seed.
void skipCheckpoints(Checkpoint& x, uint64_t count) {
    if (count < 512) {
        while (count--) advance(x);
        return;
    }
    constexpr int degree = 19937, width = (degree + 63) / 64;
    std::vector<int> terms;
    for (int b = -1; b < 32; ++b) {
        if (b >= 0 && !(0x9908b0dfu & (1u << b))) continue;
        int power = 31 - b;
        for (int i = 0; i <= power; ++i) {
            if ((i & power) != i) continue; // even binomial coefficient
            int term = MT*i + STRIDE*(power-i) + std::min(b+1, 31) - 31;
            if (term != degree) terms.push_back(term);
        }
    }

    // Enter the 19937-bit recurrent state before applying the polynomial.
    advance(x);
    --count;
    uint64_t words = count * TWISTS * MT;
    std::array<uint64_t, width> poly = {1};
    for (int bit = 63 - __builtin_clzll(words); bit >= 0; --bit) {
        // Square in GF(2) and multiply by z if this exponent bit is set.
        std::array<uint64_t, 2 * width + 1> tmp{};
        int odd = (words >> bit) & 1;
        for (int i = 0; i < width; ++i) {
            for (uint64_t w = poly[i]; w; w &= w-1) {
                int pos = 2 * (64*i + __builtin_ctzll(w)) + odd;
                tmp[pos/64] |= uint64_t(1) << (pos%64);
            }
        }
        // The two highest terms differ by more than 64, so each
        // reduction can cancel a whole word of leading coefficients.
        for (int k = width - 1; k >= 0; --k) {
            int hi = k + degree/64;
            uint64_t w = (tmp[hi] >> (degree%64)) | (tmp[hi+1] << (64-degree%64));
            if (!w) continue;
            for (int term : terms) {
                int j = k + term/64, shift = term%64;
                tmp[j] ^= w << shift;
                if (shift) tmp[j+1] ^= w >> (64-shift);
            }
        }
        std::copy_n(tmp.begin(), width, poly.begin());
        poly.back() &= (uint64_t(1) << (degree%64)) - 1;
    }

    Checkpoint result{};
    for (int k = 0; k < degree; ++k) {
        int pos = k % MT;
        if ((poly[k/64] >> (k%64)) & 1) {
            #pragma omp simd
            for (int i = 0; i < MT-pos; ++i) result[i] ^= x[pos+i];
            #pragma omp simd
            for (int i = MT-pos; i < MT; ++i) result[i] ^= x[pos+i-MT];
        }
        x[pos] = twist(x[pos], x[(pos+1)%MT], x[(pos+STRIDE)%MT]);
    }
    x = result;
}

__global__ void expandRandom(const unsigned* seeds, float* random) {
    __shared__ unsigned x[MT];
    int tid = threadIdx.x;
    for (int i = tid; i < MT; i += 208) x[i] = seeds[blockIdx.x * MT + i];
    __syncthreads();
    for (int k = 0; k < TWISTS; ++k) {
        #pragma unroll
        for (int base = 0; base < MT; base += 208) {
            int i = base + tid;
            unsigned y = twist(x[i], x[(i+1)%MT], x[(i+STRIDE)%MT]);
            __syncthreads();
            x[i] = y;
            __syncthreads();
            y ^= y >> 11;
            y ^= (y << 7) & 0x9d2c5680u;
            y ^= (y << 15) & 0xefc60000u;
            y ^= y >> 18;
            random[(blockIdx.x * TWISTS + k) * MT + i] =
                fminf(float(y) * 0x1p-32f, 0x1.fffffep-1f);
        }
    }
}

struct Group {
    unsigned mask, offset;
};

constexpr int THREADS = 128;
__global__ void factors(const Triangle* tris, const float* areas, const Node* nodes,
                        const int* indices, const Group* groups, const float4* random,
                        unsigned base, size_t start, size_t end, int first, int n,
                        float* weight, unsigned char* delay, unsigned* nonzero) {
    int tid = threadIdx.x, ray = tid % NUM_RAYS;
    size_t pair = start + blockIdx.x * (THREADS / NUM_RAYS) + tid / NUM_RAYS;
    if (pair >= end) return;
    int i = first + pair / n, j = pair % n;
    Group g = groups[(pair - start) / 32];
    unsigned bit = 1u << (pair % 32);
    if (!(g.mask & bit)) {
        if (!ray) {
            weight[pair] = 0;
            delay[pair] = 0;
        }
        return;
    }
    unsigned sample = g.offset - base + __popc(g.mask & (bit - 1));
    float4 u = random[sample * NUM_RAYS + ray];
    Triangle a = tris[i], b = tris[j];
    Vec3 from = randomPointInTriangle(a, u.x, u.y);
    Vec3 v = randomPointInTriangle(b, u.z, u.w) - from;
    float sq = v.squaredNorm(), len = sqrtf(sq);
    float ci = v.dot(a.normal()) / len, cj = (-v).dot(b.normal()) / len;
    float value = 0;
    if (sq >= EPSILON && ci > 0 && cj > 0 && !blocked(from, v, len, i, j, tris, nodes, indices))
        value = (ci * cj) / (PI * sq);

    // Keep the original accumulation order within each half warp.
    __shared__ float contributions[THREADS];
    contributions[tid] = value;
    __syncwarp(0xffffu << (tid & 16));
    if (!ray) {
        float sum = 0;
        #pragma unroll
        for (int r = 0; r < NUM_RAYS; ++r) sum += contributions[tid + r];
        float kij = sum * INV_NUM_RAYS;
        weight[pair] = fminf(kij * areas[j], ONE);
        delay[pair] = int(ceilf((a.center() - b.center()).norm() * INV_WAVE_SPEED));
        if (nonzero && kij > EPSILON) atomicAdd(nonzero + pair / n, 1u);
    }
}

struct SimulationState {
    int numTriangles, numTimesteps, first, rows, sourceIndex;
    float reflectivity;
    std::vector<Triangle> triangles;
    std::vector<int> counts, offsets;
    std::vector<float> distances;
    DeviceArray<float> weight, radB;
    // The diameter is 20 and wave speed is 0.5, so delays fit in a byte.
    DeviceArray<unsigned char> delay;
    uint64_t nonZeroKij = 0;
    int receivedEnergy = 0;
    bool validate;
};

void initializeSimulation(SimulationState& s, int subdivisions, int steps,
                          size_t source, float rho) {
    s.triangles = IcosphereMesh(subdivisions, 10.0f).triangles;
    int n = s.numTriangles = s.triangles.size();
    s.numTimesteps = steps;
    s.sourceIndex = source % n;
    s.reflectivity = rho;
    s.counts.resize(ranks);
    s.offsets.resize(ranks);
    for (int r = 0; r < ranks; ++r) {
        s.offsets[r] = int64_t(n) * r / ranks;
        s.counts[r] = int64_t(n) * (r + 1) / ranks - s.offsets[r];
    }
    s.first = s.offsets[rankId];
    s.rows = s.counts[rankId];
    s.weight.allocate(size_t(s.rows) * n);
    s.delay.allocate(size_t(s.rows) * n);
    s.radB.allocate(size_t(steps) * n);
    if (!rankId) {
        s.distances.resize(n);
        printf("Generated icosphere mesh with %d triangles\n", n);
    }
}

void computeFormFactors(SimulationState& s) {
    if (!rankId) printf("Computing form factors and time delays...\n");
    int n = s.numTriangles;
    size_t pairs = size_t(s.rows) * n;
    Octree tree;
    tree.build(s.triangles);
    std::vector<Node> nodes;
    std::vector<int> indices;
    flatten(tree, nodes, indices);
    std::vector<float> areas(n);
    std::vector<Vec3> normals(n);
    for (int i = 0; i < n; ++i) {
        areas[i] = s.triangles[i].area();
        normals[i] = s.triangles[i].normal();
    }

    // Prefix counts assign random samples only to pairs passing the cull.
    std::vector<Group> groups((pairs + 31) / 32);
    int threads = std::min({omp_get_max_threads(), 32, int(2 + pairs / 16384)});
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (size_t g = 0; g < groups.size(); ++g) {
        unsigned mask = 0;
        int i = s.first + g * 32 / n, j = g * 32 % n;
        for (unsigned b = 0; b < 32 && g * 32 + b < pairs; ++b) {
            if (i != j && normals[i].dot(normals[j]) <= 0.99f) mask |= 1u << b;
            if (++j == n) { j = 0; ++i; }
        }
        groups[g].mask = mask;
    }
    uint64_t count = 0, prefix = 0;
    for (auto& g : groups) {
        g.offset = unsigned(count);
        count += __builtin_popcount(g.mask);
    }
    MPI_Exscan(&count, &prefix, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    if (!rankId) prefix = 0;

    DeviceArray<Triangle> tris(n);
    DeviceArray<float> deviceAreas(n);
    DeviceArray<Node> deviceNodes(nodes.size());
    DeviceArray<int> deviceIndices(indices.size());
    tris.upload(s.triangles.data(), n);
    deviceAreas.upload(areas.data(), n);
    deviceNodes.upload(nodes.data(), nodes.size());
    deviceIndices.upload(indices.data(), indices.size());
    DeviceArray<unsigned> totals(s.rows);
    if (s.validate) CUDA_CHECK(cudaMemset(totals.data, 0, s.rows * sizeof(unsigned)));

    Checkpoint x;
    x[0] = 42;
    for (unsigned i = 1; i < MT; ++i)
        x[i] = 1812433253u * (x[i-1] ^ (x[i-1] >> 30)) + i;
    uint64_t checkpoint = prefix / PAIRS;
    skipCheckpoints(x, checkpoint);

    constexpr size_t batch = 1 << 19;
    size_t capacity = std::min(batch, pairs) / PAIRS + 2;
    std::vector<Checkpoint> seeds(capacity);
    DeviceArray<unsigned> deviceSeeds(capacity * MT);
    DeviceArray<float> random(capacity * MT * TWISTS);
    DeviceArray<Group> deviceGroups((std::min(batch, pairs) + 31) / 32);
    for (size_t start = 0; start < pairs; start += batch) {
        size_t end = std::min(start + batch, pairs);
        Group last = groups[(end - 1) / 32];
        // Offsets and base wrap together modulo 2^32. Their difference
        // is always bounded by the batch size plus one checkpoint.
        unsigned base = unsigned(checkpoint * PAIRS - prefix);
        unsigned draws = last.offset + __builtin_popcount(last.mask) - base;
        unsigned blocks = (draws + PAIRS - 1) / PAIRS;
        for (unsigned k = 0; k < blocks; ++k) {
            seeds[k] = x;
            if (k + 1 < blocks || (end < pairs && draws % PAIRS == 0)) {
                advance(x);
                ++checkpoint;
            }
        }
        deviceGroups.upload(groups.data() + start / 32, (end - start + 31) / 32);
        if (blocks) {
            deviceSeeds.upload(seeds.front().data(), blocks * MT);
            expandRandom<<<blocks, 208>>>(deviceSeeds.data, random.data);
        }
        factors<<<(end - start + 7) / 8, THREADS>>>(tris.data, deviceAreas.data,
            deviceNodes.data, deviceIndices.data, deviceGroups.data,
            reinterpret_cast<float4*>(random.data), base, start, end, s.first, n,
            s.weight.data, s.delay.data, s.validate ? totals.data : nullptr);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    if (s.validate) {
        std::vector<unsigned> values(s.rows);
        if (s.rows) CUDA_CHECK(cudaMemcpy(values.data(), totals.data, s.rows * sizeof(unsigned), cudaMemcpyDeviceToHost));
        uint64_t local = 0;
        for (auto v : values) local += v;
        MPI_Reduce(&local, &s.nonZeroKij, 1, MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD);
    }
    MPI_Barrier(MPI_COMM_WORLD);
}

// One block per receiver. Gather delayed contributions in parallel, then
// add them in emitter order to preserve single-precision rounding.
__global__ void propagate(const float* weight, const unsigned char* delay,
                          float* history, int first, int n, int t,
                          float rho, int source, bool on) {
    __shared__ float terms[256];
    int row = blockIdx.x, tid = threadIdx.x;
    float sum = 0;
    for (int base = 0; base < n; base += 256) {
        int j = base + tid;
        float term = 0;
        if (j < n) {
            size_t p = size_t(row) * n + j;
            int dt = delay[p];
            if (dt && t >= dt && weight[p] > 0) {
                float rad = history[size_t(t - dt) * n + j];
                if (rad > 0) term = __fmul_rn(weight[p], rad);
            }
        }
        terms[tid] = term;
        __syncthreads();
        if (!tid) {
            #pragma unroll 16
            for (int k = 0; k < 256; ++k) sum += terms[k];
        }
        __syncthreads();
    }
    int i = first + row;
    if (!tid) history[size_t(t) * n + i] = rho * sum + float(on && i == source);
}

void runSimulation(SimulationState& s) {
    if (!rankId) printf("Running wave propagation simulation...\n");
    int n = s.numTriangles;
    float* buffer = nullptr;
    if (ranks > 1) CUDA_CHECK(cudaMallocHost(&buffer, n * sizeof(float)));
    for (int t = 0; t < s.numTimesteps; ++t) {
        if (s.rows) propagate<<<s.rows, 256>>>(s.weight.data, s.delay.data, s.radB.data,
            s.first, n, t, s.reflectivity, s.sourceIndex, t < s.numTimesteps / 2);
        if (ranks > 1) {
            float* current = s.radB.data + size_t(t) * n;
            CUDA_CHECK(cudaMemcpy(buffer + s.first, current + s.first, s.rows * sizeof(float), cudaMemcpyDeviceToHost));
            MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_FLOAT, buffer, s.counts.data(), s.offsets.data(), MPI_FLOAT, MPI_COMM_WORLD);
            CUDA_CHECK(cudaMemcpy(current, buffer, n * sizeof(float), cudaMemcpyHostToDevice));
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    if (buffer) CUDA_CHECK(cudaFreeHost(buffer));
}

__global__ void correlate(const float* history, int first, int n, int steps, int source,
                          float* distances, int* received) {
    int i = first + blockIdx.x, tid = threadIdx.x;
    float best = 0;
    int lag = 0;
    for (int t = tid; t < steps; t += THREADS) {
        float sum = 0;
        bool energy = false;
        for (int tt = t; tt < steps; ++tt) {
            float b = history[size_t(tt) * n + i];
            energy |= b > EPSILON;
            float a = history[size_t(tt - t) * n + source];
            sum += __fmul_rn(a, b);
        }
        if (received && !t && energy) atomicAdd(received, 1);
        if (sum > best) { best = sum; lag = t; }
    }
    __shared__ float scores[THREADS];
    __shared__ int lags[THREADS];
    scores[tid] = best;
    lags[tid] = lag;
    for (int stride = THREADS / 2; stride; stride /= 2) {
        __syncthreads();
        if (tid < stride) {
            int other = tid + stride;
            if (scores[other] > best || (scores[other] == best && lags[other] < lag)) {
                scores[tid] = best = scores[other];
                lags[tid] = lag = lags[other];
            }
        }
    }
    if (!tid) distances[blockIdx.x] = lag * WAVE_SPEED;
}

void computeDistances(SimulationState& s) {
    if (!rankId) printf("Computing distances via cross-correlation...\n");
    DeviceArray<float> distances(s.rows);
    DeviceArray<int> received(1);
    CUDA_CHECK(cudaMemset(received.data, 0, sizeof(int)));
    if (s.rows) correlate<<<s.rows, THREADS>>>(s.radB.data, s.first, s.numTriangles,
        s.numTimesteps, s.sourceIndex, distances.data, s.validate ? received.data : nullptr);
    std::vector<float> local(s.rows);
    if (s.rows) CUDA_CHECK(cudaMemcpy(local.data(), distances.data, s.rows * sizeof(float), cudaMemcpyDeviceToHost));
    MPI_Gatherv(local.data(), s.rows, MPI_FLOAT, s.distances.data(), s.counts.data(),
                s.offsets.data(), MPI_FLOAT, 0, MPI_COMM_WORLD);
    if (s.validate) {
        int count;
        CUDA_CHECK(cudaMemcpy(&count, received.data, sizeof(int), cudaMemcpyDeviceToHost));
        MPI_Reduce(&count, &s.receivedEnergy, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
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

    for (size_t i = 0; i < state.distances.size(); ++i) {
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
    printf("  Non-zero distances: %d/%d\n", nonZeroCount, state.numTriangles);

    // Check source distance is zero or very small
    val_t srcDist = state.distances[state.sourceIndex];
    if (srcDist > WAVE_SPEED * 2) {
        printf("  WARNING: Source triangle distance is non-zero: %.4f\n", srcDist);
    }

    // Check radiosity propagation (some triangles should have received energy)
    int receivedEnergy = state.receivedEnergy;
    printf("  Triangles receiving energy: %d/%d\n", receivedEnergy, state.numTriangles);

    if (receivedEnergy == 0) {
        printf("  ERROR: No triangles received energy - simulation failed\n");
        return false;
    }

    // Check Kij matrix (should have some non-zero entries)
    uint64_t nonZeroKij = state.nonZeroKij;
    size_t pairs = size_t(state.numTriangles) * state.numTriangles;
    printf("  Non-zero form factors: %" PRIu64 "/%zu (%.2f%%)\n",
           nonZeroKij, pairs, 100.0f * nonZeroKij / float(pairs));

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
    for (size_t i = 0; i < state.distances.size(); ++i) {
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

int benchmark(int argc, char** argv) {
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
            if (!rankId) printUsage(argv[0]);
            return 0;
        } else {
            if (!rankId) printf("Unknown option: %s\n", argv[i]);
            if (!rankId) printUsage(argv[0]);
            return 1;
        }
    }

    int subdivisions = getSubdivisionsForTriangleCount(targetTriangles);

    if (timesteps < 0) {
        if (!rankId) fprintf(stderr, "Invalid timestep count\n");
        return 1;
    }
    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rankId, MPI_INFO_NULL, &local);
    int localRank, devices;
    MPI_Comm_rank(local, &localRank);
    MPI_Comm_free(&local);
    CUDA_CHECK(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "Rank %d has no CUDA device\n", rankId);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CUDA_CHECK(cudaSetDevice(localRank % devices));

    if (!rankId) {
        printf("Room Response Simulation Benchmark\n");
        printf("===================================\n");
        printf("Target triangles: %d (using %d subdivisions)\n", targetTriangles, subdivisions);
        printf("Timesteps: %d\n", timesteps);
        printf("Source triangle: %d\n", sourceIdx);
        printf("Reflectivity: %.2f\n", reflectivity);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("\n");
    }
    SimulationState state;
    state.validate = validate;
    initializeSimulation(state, subdivisions, timesteps,
                         static_cast<size_t>(sourceIdx), reflectivity);

    MPI_Barrier(MPI_COMM_WORLD);

    // Precomputation
    auto startPre = std::chrono::high_resolution_clock::now();

    computeFormFactors(state);

    auto endPre = std::chrono::high_resolution_clock::now();
    auto preDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endPre - startPre).count();

    if (!rankId) printf("Precomputation time: %ld ms\n", preDuration);

    // Simulation
    auto startSim = std::chrono::high_resolution_clock::now();

    runSimulation(state);

    auto endSim = std::chrono::high_resolution_clock::now();
    auto simDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endSim - startSim).count();

    if (!rankId) printf("Simulation time: %ld ms\n", simDuration);

    // Distance computation
    auto startDist = std::chrono::high_resolution_clock::now();

    computeDistances(state);

    auto endDist = std::chrono::high_resolution_clock::now();
    long localTime = std::chrono::duration_cast<std::chrono::milliseconds>(endDist - startPre).count();
    long totalTime = 0;
    MPI_Reduce(&localTime, &totalTime, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rankId) return 0;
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

    // Storage for the local propagation matrices and replicated history
    size_t memKij = n * state.rows * sizeof(val_t);
    size_t memTau = n * state.rows * sizeof(unsigned char);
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
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Comm_rank(MPI_COMM_WORLD, &rankId);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    int result = benchmark(argc, argv);
    MPI_Bcast(&result, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return result;
}

