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

    // Make contraction order explicit so CPU and GPU agree near culling thresholds.
    __host__ __device__ val_t dot(const Vec3& o) const {
        return fmaf(z, o.z, fmaf(x, o.x, y * o.y));
    }
    __host__ __device__ Vec3 cross(const Vec3& o) const {
        return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
    }

    __host__ __device__ val_t squaredNorm() const { return dot(*this); }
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
                #pragma omp task shared(childIndices) firstprivate(i, childMin, childMax) if(childIndices[i].size() >= 128)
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
        triangles.resize(faces.size());
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < faces.size(); ++i) {
            const auto& face = faces[i];
            // Reverse winding to make normals point inward
            triangles[i] = Triangle(vertices[face[2]], vertices[face[1]], vertices[face[0]]);
        }
    }
};

// ============================================================================

static void checkCuda(cudaError_t status, int line) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA failure at line %d: %s\n", line, cudaGetErrorString(status));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}
#define CUDA(call) checkCuda((call), __LINE__)

template<class T>
struct DeviceBuffer {
    T* data;
    explicit DeviceBuffer(size_t count) {
        CUDA(cudaMalloc(&data, std::max(count, size_t(1)) * sizeof(T)));
    }
    explicit DeviceBuffer(const std::vector<T>& v) : DeviceBuffer(v.size()) {
        if (!v.empty()) CUDA(cudaMemcpy(data, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { cudaFree(data); }
};

// A preorder traversal needs no per-thread stack. A miss skips the entire subtree.
struct Node {
    Vec3 center;
    int end;
    Vec3 halfExtent;
    int begin, count;

    __device__ bool rayIntersectsBox(const Vec3& p1, const Vec3& p2) const {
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

};

void flatten(const Octree& tree, std::vector<Node>& nodes, std::vector<int>& indices) {
    size_t i = nodes.size();
    nodes.push_back({tree.center, 0, tree.halfExtent, int(indices.size()),
                     int(tree.triangleIndices.size())});
    indices.insert(indices.end(), tree.triangleIndices.begin(), tree.triangleIndices.end());
    for (const auto& child : tree.children)
        if (child) flatten(*child, nodes, indices);
    nodes[i].end = int(nodes.size());
}

// MT19937 checkpoints let CUDA blocks independently expand consecutive pieces
// of the original stream. The host only advances the untempered recurrence.
constexpr int MT = 624;
constexpr int rounds = 16;
constexpr int wordsPerBlock = MT * rounds;
constexpr int pairsPerBlock = wordsPerBlock / (4 * NUM_RAYS);

__host__ __device__ inline unsigned twist(unsigned a, unsigned b, unsigned c) {
    unsigned y = (a & 0x80000000u) | (b & 0x7fffffffu);
    return c ^ (y >> 1) ^ ((0u - (y & 1u)) & 0x9908b0dfu);
}

struct RandomStream {
    unsigned x[MT * 2];
    RandomStream() {
        x[0] = 42;
        for (unsigned i = 1; i < MT; ++i)
            x[i] = 1812433253u * (x[i-1] ^ (x[i-1] >> 30)) + i;
    }
    // Jump to a rank's first draw in logarithmic time. For the MT recurrence,
    // a shift by k is x^k modulo its characteristic polynomial over GF(2).
    // With D=x^624+x^397, eliminating the 32 bits of the twist gives
    // x^31 P = D^32 + x^31 + sum_i a_i x^(i+1) D^(31-i).
    void skip(size_t words) {
        if (words < (1u << 23)) {
            advance(words);
            return;
        }
        constexpr int degree = 19937;
        constexpr int units = (degree+63)/64;
        std::vector<int> terms{0, 397*32-31};
        for (int i = 0; i < 31; ++i) {
            if (!(0x9908b0dfu & (1u << i))) continue;
            int m = 31-i;
            for (int j = 0; j <= m; ++j)
                if ((j & m) == j) terms.push_back(i-30 + 397*m + 227*j);
        }

        // The seed's low 31 bits are discarded by the first twist.
        --words;
        std::array<uint64_t, units*2> bits{};
        bits[0] = 1;
        for (int bit = 63-__builtin_clzll(words); bit >= 0; --bit) {
            int extra = (words >> bit) & 1;
            // Square and multiply by x if this exponent bit is set.
            for (int k = units-1; k >= 0; --k) {
                uint64_t v = bits[k];
                bits[2*k] = bits[2*k+1] = 0;
                while (v) {
                    int pos = 2*__builtin_ctzll(v)+extra;
                    bits[2*k+pos/64] |= uint64_t(1) << (pos%64);
                    v &= v-1;
                }
            }
            // The next highest term is 623 degrees lower, so a whole
            // word of leading coefficients can be reduced at once.
            for (int k = 2*units-1; k >= degree/64; --k) {
                int shift = std::max(0, degree-64*k);
                uint64_t v = bits[k] >> shift;
                if (!v) continue;
                bits[k] ^= v << shift;
                for (int term : terms) {
                    int pos = 64*k+shift-degree+term;
                    bits[pos/64] ^= v << (pos%64);
                    if (pos%64) bits[pos/64+1] ^= v >> (64-pos%64);
                }
            }
        }
        std::vector<unsigned> initial(degree+MT);
        memcpy(initial.data(), x, MT*sizeof(unsigned));
        for (int i = 0; i < degree; ++i)
            initial[i+MT] = twist(initial[i], initial[i+1], initial[i+397]);
        std::fill_n(x, MT, 0u);
        for (int i = 0; i < degree; ++i) {
            if ((bits[i/64] >> (i%64)) & 1) {
                #pragma omp simd
                for (int j = 0; j < MT; ++j) x[j] ^= initial[i+1+j];
            }
        }
    }

    void advance(size_t words) {
        while (words >= MT) {
            #pragma omp simd
            for (int i = 0; i < 227; ++i)
                x[i] = twist(x[i], x[i+1], x[i+397]);
            #pragma omp simd safelen(227)
            for (int i = 227; i < MT-1; ++i)
                x[i] = twist(x[i], x[i+1], x[i-227]);
            x[MT-1] = twist(x[MT-1], x[0], x[396]);
            words -= MT;
        }
        for (size_t i = 0; i < words; ++i)
            x[i+MT] = twist(x[i], x[i+1], x[i+397]);
        if (words) memmove(x, x+words, MT*sizeof(unsigned));
    }
};

__global__ void expandRandom(const unsigned* seeds, float* samples) {
    // Each group of 208 reads only earlier groups (recurrence lag 227).
    __shared__ unsigned x[4 * 208];
    int lane = threadIdx.x;
    for (int i = lane; i < MT; i += 208)
        x[i] = seeds[blockIdx.x * MT + i];
    __syncthreads();
    for (int step = 0; step < 3 * rounds; ++step) {
        int i = (step % 4) * 208 + lane;
        unsigned y = twist(x[i], x[(i+1)%832], x[(i+397)%832]);
        x[(i+MT)%832] = y;
        __syncthreads();
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        y ^= y >> 18;
        samples[blockIdx.x * wordsPerBlock + step * 208 + lane] =
            fminf(float(y) * 0x1p-32f, 0x1.fffffep-1f);
    }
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

    if (std::abs(det) < EPSILON) return 1e30f;

    val_t invDet = 1.0f / det;
    Vec3 tvec = orig - v0;
    val_t u = tvec.dot(pvec) * invDet;
    if (u < 0.0f || u > 1.0f) return 1e30f;

    Vec3 qvec = tvec.cross(e1);
    val_t v = dir.dot(qvec) * invDet;
    if (v < 0.0f || u + v > 1.0f) return 1e30f;

    return e2.dot(qvec) * invDet;
}

// ============================================================================

struct Geometry {
    const Triangle* triangles;
    const Node* nodes;
    const int* indices;
    const float* areas;

    __device__ bool blocked(Vec3 a, Vec3 b, Vec3 dir, float len, int i, int j) const {
        for (int k = 0; k < nodes[0].end;) {
            const Node& node = nodes[k];
            if (k && !node.rayIntersectsBox(a, b)) {
                k = node.end;
                continue;
            }
            for (int p = node.begin; p < node.begin + node.count; ++p) {
                int id = indices[p];
                if (id == i || id == j) continue;
                const Triangle& t = triangles[id];
                float d = rayTriangleIntersect(a, dir, t.a, t.b, t.c);
                if (d > EPSILON && d < len - EPSILON) return true;
            }
            ++k;
        }
        return false;
    }

    __device__ float trace(int i, int j, float4 r) const {
        const Triangle& a = triangles[i];
        const Triangle& b = triangles[j];
        Vec3 p = randomPointInTriangle(a, r.x, r.y);
        Vec3 q = randomPointInTriangle(b, r.z, r.w);
        Vec3 v = q - p;
        float dd = v.squaredNorm();
        if (dd < EPSILON) return 0;
        float len = sqrtf(dd);
        float ci = v.dot(a.normal()) / len;
        float cj = (-v).dot(b.normal()) / len;
        if (ci <= 0 || cj <= 0 || blocked(p, q, v / len, len, i, j)) return 0;
        return (ci * cj) / (PI * dd);
    }
};

// One half warp samples a directed pair. Sum in ray order to preserve rounding.
__global__ void formFactors(Geometry g, int n, int first, int count, int rows,
                            const int* offsets, const float4* random,
                            float* weights, unsigned char* delays, int* stats) {
    __shared__ float contributions[128];
    int pair = blockIdx.x * (128 / NUM_RAYS) + threadIdx.x / NUM_RAYS;
    if (pair >= count) return;
    int i = first + pair / n, j = pair % n;
    int lane = threadIdx.x % NUM_RAYS;
    int offset = offsets[pair];
    float value = 0;
    if (offset >= 0)
        value = g.trace(i, j, random[offset * NUM_RAYS + lane]);
    contributions[threadIdx.x] = value;
    __syncwarp();
    if (lane == 0) {
        float sum = 0;
        #pragma unroll
        for (int r = 0; r < NUM_RAYS; ++r)
            sum += contributions[threadIdx.x + r];
        float kij = sum * INV_NUM_RAYS;
        float d = (g.triangles[i].center() - g.triangles[j].center()).norm();
        int delay = int(ceilf(d * INV_WAVE_SPEED));
        size_t pos = size_t(j)*rows + pair/n;
        weights[pos] = fminf(kij * g.areas[j], ONE);
        delays[pos] = delay;  // diameter 20, at most 40 timesteps
        if (kij > EPSILON) atomicAdd(stats, 1);
        if (kij > 0) atomicMin(stats+1, delay);
    }
}

struct Partition {
    int rank, ranks, n, first, rows;
    std::vector<int> counts, starts;

    explicit Partition(int size) : n(size) {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &ranks);
        for (int r = 0; r < ranks; ++r) {
            starts.push_back(int(int64_t(n)*r/ranks));
            counts.push_back(int(int64_t(n)*(r+1)/ranks) - starts.back());
        }
        first = starts[rank];
        rows = counts[rank];
    }
};

struct SimulationState {
    size_t numTriangles, numTimesteps, sourceIndex;
    std::vector<float> distances;
    long long nonZeroKij = 0;
    int receivedEnergy = 0;
};

int precompute(const Partition& p, const std::vector<Triangle>& tris,
               float* weights, unsigned char* delays, SimulationState& state) {
    Octree tree;
    tree.build(tris);
    std::vector<Node> nodes;
    std::vector<int> indices;
    flatten(tree, nodes, indices);
    std::vector<float> areas(p.n);
    std::vector<int> active(p.rows);
    #pragma omp parallel for
    for (int j = 0; j < p.n; ++j) areas[j] = tris[j].area();

    auto samplePair = [&](int row, int j) {
        int i = row + p.first;
        return i != j && tris[i].normal().dot(tris[j].normal()) <= 0.99f;
    };
    long long total = 0, prefix = 0;
    #pragma omp parallel for reduction(+:total)
    for (int i = 0; i < p.rows; ++i) {
        int count = 0;
        for (int j = 0; j < p.n; ++j) count += samplePair(i, j);
        active[i] = count;
        total += count;
    }
    MPI_Exscan(&total, &prefix, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    RandomStream stream;
    if (p.rank) stream.skip(prefix * 4 * NUM_RAYS);

    DeviceBuffer<Triangle> triangles(tris);
    DeviceBuffer<Node> hierarchy(nodes);
    DeviceBuffer<int> ids(indices);
    DeviceBuffer<float> area(areas);
    Geometry g{triangles.data, hierarchy.data, ids.data, area.data};

    int batch = std::min(p.rows, (1 << 19) / p.n);
    int capacity = batch * p.n;
    int blocks = (capacity + pairsPerBlock-1) / pairsPerBlock;
    std::vector<unsigned> checkpoints(blocks * MT);
    std::vector<int> offsets(capacity), start(batch+1);
    DeviceBuffer<unsigned> seeds(checkpoints.size());
    DeviceBuffer<float> random(blocks * wordsPerBlock);
    // Separate counters let the host prepare the next batch during ray traversal.
    int batches = batch ? (p.rows+batch-1)/batch : 0;
    std::vector<int> info(2*batches);
    for (int i = 0; i < batches; ++i) info[2*i+1] = 41;
    DeviceBuffer<int> mapping(capacity), stats(info);
    long long nonzero = 0;
    int minDelay = 41;
    for (int row = 0; row < p.rows; row += batch) {
        int rows = std::min(batch, p.rows-row);
        for (int i = 0; i < rows; ++i) start[i+1] = start[i] + active[row+i];
        #pragma omp parallel for
        for (int i = 0; i < rows; ++i) {
            int k = start[i];
            for (int j = 0; j < p.n; ++j)
                offsets[i*p.n+j] = samplePair(row+i, j) ? k++ : -1;
        }
        int used = (start[rows] + pairsPerBlock-1) / pairsPerBlock;
        for (int k = 0; k < used; ++k) {
            memcpy(&checkpoints[k*MT], stream.x, MT*sizeof(unsigned));
            stream.advance(std::min(pairsPerBlock, start[rows]-k*pairsPerBlock) * 4 * NUM_RAYS);
        }
        int count = rows*p.n;
        CUDA(cudaMemcpy(mapping.data, offsets.data(), count*sizeof(int), cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(seeds.data, checkpoints.data(), used*MT*sizeof(unsigned), cudaMemcpyHostToDevice));
        if (used) expandRandom<<<used, 208>>>(seeds.data, random.data);
        size_t base = row;
        formFactors<<<(count+7)/8,128>>>(g, p.n, p.first+row, count, p.rows, mapping.data,
            reinterpret_cast<float4*>(random.data), weights+base, delays+base, stats.data+2*(row/batch));
        CUDA(cudaGetLastError());
    }
    if (batches) CUDA(cudaMemcpy(info.data(), stats.data, info.size()*sizeof(int), cudaMemcpyDeviceToHost));
    for (int i = 0; i < batches; ++i) {
        nonzero += info[2*i];
        minDelay = std::min(minDelay, info[2*i+1]);
    }
    MPI_Reduce(&nonzero, &state.nonZeroKij, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &minDelay, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    return std::max(1, minDelay);
}

// Adjacent threads read adjacent receivers. Each thread accumulates emitters
// in the original order, including the rounding of individual products.
__global__ void propagate(int n, int rows, int first, int time, int steps, int source,
                          float rho, const float* weights, const unsigned char* delays,
                          const float* history, float* output) {
    int t = time + blockIdx.y;
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float sum = 0;
    #pragma unroll 8
    for (int j = 0; j < n; ++j) {
        size_t pos = size_t(j)*rows+row;
        int delay = delays[pos];
        float w = weights[pos];
        if (w > 0 && t >= delay) {
            float b = history[size_t(t-delay)*n+j];
            if (b > 0) sum += __fmul_rn(w, b);
        }
    }
    float emission = first+row == source && t < steps/2 ? ONE : ZERO;
    output[blockIdx.y * rows + row] = rho * sum + emission;
}

void simulate(const Partition& p, int window, int steps, int source, float rho,
              const float* weights, const unsigned char* delays, float* history) {
    // No receiver depends on another time within the minimum delay window.
    // Stage only new rows for MPI, including on systems without CUDA-aware MPI.
    DeviceBuffer<float> local(size_t(window)*p.rows);
    std::vector<int> counts(p.ranks), starts(p.ranks);
    std::vector<float> packed, ordered;
    if (p.ranks > 1) {
        packed.resize(size_t(window)*p.n);
        ordered.resize(packed.size());
    }
    for (int t = 0; t < steps;) {
        int length = std::min(window, steps-t);
        float* dest = history + size_t(t)*p.n;
        if (p.rows) {
            propagate<<<dim3((p.rows+63)/64,length),64>>>(p.n, p.rows, p.first, t, steps, source, rho,
                weights, delays, history, p.ranks == 1 ? dest : local.data);
            CUDA(cudaGetLastError());
        }
        t += length;
        if (p.ranks == 1) continue;
        for (int r = 0; r < p.ranks; ++r) {
            counts[r] = length*p.counts[r];
            starts[r] = length*p.starts[r];
        }
        CUDA(cudaMemcpy(packed.data()+starts[p.rank], local.data,
                        counts[p.rank]*sizeof(float), cudaMemcpyDeviceToHost));
        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_FLOAT, packed.data(), counts.data(),
                       starts.data(), MPI_FLOAT, MPI_COMM_WORLD);
        for (int r = 0; r < p.ranks; ++r)
            for (int s = 0; s < length; ++s)
                memcpy(ordered.data()+s*p.n+p.starts[r], packed.data()+starts[r]+s*p.counts[r],
                       p.counts[r]*sizeof(float));
        CUDA(cudaMemcpy(dest, ordered.data(), size_t(length)*p.n*sizeof(float), cudaMemcpyHostToDevice));
    }
    CUDA(cudaDeviceSynchronize());
}

// Each lane evaluates whole lags in ascending sample order. A strict maximum
// with earliest-lag tie breaking matches the original cross-correlation.
__global__ void correlate(const float* history, int n, int first, int steps, int source,
                          float* distances, int* received) {
    int i = first + blockIdx.x;
    __shared__ float maxima[128];
    __shared__ int lags[128];
    int lane = threadIdx.x;
    float maximum = 0;
    int best = 0;
    for (int lag = lane; lag < steps; lag += 128) {
        float sum = 0;
        for (int t = lag; t < steps; ++t)
            sum += __fmul_rn(history[size_t(t-lag)*n+source], history[size_t(t)*n+i]);
        if (sum > maximum) {
            maximum = sum;
            best = lag;
        }
    }
    maxima[lane] = maximum;
    lags[lane] = best;
    __syncthreads();
    for (int d = 64; d; d >>= 1) {
        if (lane < d && (maxima[lane+d] > maxima[lane] ||
            (maxima[lane+d] == maxima[lane] && lags[lane+d] < lags[lane]))) {
            maxima[lane] = maxima[lane+d];
            lags[lane] = lags[lane+d];
        }
        __syncthreads();
    }
    if (!lane) {
        distances[blockIdx.x] = WAVE_SPEED * lags[0];
        for (int t = 0; t < steps; ++t)
            if (history[size_t(t)*n+i] > EPSILON) {
                atomicAdd(received, 1);
                break;
            }
    }
}

void computeDistances(const Partition& p, const float* history, SimulationState& state) {
    DeviceBuffer<float> result(p.rows);
    DeviceBuffer<int> received(1);
    CUDA(cudaMemset(received.data, 0, sizeof(int)));
    if (p.rows)
        correlate<<<p.rows,128>>>(history, p.n, p.first, state.numTimesteps,
                                 state.sourceIndex, result.data, received.data);
    std::vector<float> local(p.rows);
    int count;
    CUDA(cudaMemcpy(&count, received.data, sizeof(int), cudaMemcpyDeviceToHost));
    if (p.rows) CUDA(cudaMemcpy(local.data(), result.data, p.rows*sizeof(float), cudaMemcpyDeviceToHost));
    MPI_Reduce(&count, &state.receivedEnergy, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    if (!p.rank) state.distances.resize(p.n);
    MPI_Gatherv(local.data(), p.rows, MPI_FLOAT, state.distances.data(), p.counts.data(),
                p.starts.data(), MPI_FLOAT, 0, MPI_COMM_WORLD);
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
    long long nonZeroKij = state.nonZeroKij;
    printf("  Non-zero form factors: %lld/%zu (%.2f%%)\n",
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

    if (timesteps < 0) {
        if (!rank) fprintf(stderr, "Timesteps must be non-negative\n");
        return 1;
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
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int localRank, devices;
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_free(&node);
    CUDA(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "A CUDA device is required\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CUDA(cudaSetDevice(localRank % devices));
    if (!getenv("OMP_NUM_THREADS")) omp_set_num_threads(std::min(8, omp_get_max_threads()));

    IcosphereMesh mesh(subdivisions, 10.0f);
    Partition p(int(mesh.triangles.size()));
    SimulationState state{mesh.triangles.size(), size_t(timesteps), size_t(sourceIdx)%p.n, {}};
    if (!rank) printf("Generated icosphere mesh with %d triangles\n", p.n);
    DeviceBuffer<float> weights(size_t(p.rows)*p.n), history(size_t(timesteps)*p.n);
    DeviceBuffer<unsigned char> delays(size_t(p.rows)*p.n);

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    int window = precompute(p, mesh.triangles, weights.data, delays.data, state);
    double afterPre = MPI_Wtime();
    simulate(p, window, timesteps, state.sourceIndex, reflectivity,
             weights.data, delays.data, history.data);
    double afterSim = MPI_Wtime();
    computeDistances(p, history.data, state);
    double end = MPI_Wtime();
    double localElapsedMs = (end-start)*1000;
    double maxElapsedMs = 0;
    MPI_Reduce(&localElapsedMs, &maxElapsedMs, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank) return 0;
    long preDuration = long((afterPre-start)*1000);
    long simDuration = long((afterSim-afterPre)*1000);
    long distDuration = long((end-afterSim)*1000);
    printf("Precomputation time: %ld ms\n", preDuration);
    printf("Simulation time: %ld ms\n", simDuration);
    printf("Distance computation time: %ld ms\n", distDuration);

    // Total time
    long totalTime = long(maxElapsedMs);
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

    // Global storage for the two distributed matrices and one history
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
