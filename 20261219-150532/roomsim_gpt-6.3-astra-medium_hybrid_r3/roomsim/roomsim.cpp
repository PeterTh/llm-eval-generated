/**
 * Room Response Simulation Benchmark
 * 
 * This is a hybrid MPI, OpenMP and CUDA implementation of room impulse response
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

    // Match the native build's fused geometry operations while keeping
    // products in the ordered propagation and correlation sums unfused.
    __host__ __device__ val_t dot(const Vec3& o) const {
        return fmaf(z, o.z, fmaf(x, o.x, y * o.y));
    }
    __host__ __device__ Vec3 cross(const Vec3& o) const {
        return {fmaf(y, o.z, -z * o.y), fmaf(z, o.x, -x * o.z), fmaf(x, o.y, -y * o.x)};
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
        : a(a), b(b), c(c) {
        // Preserve the native mesh constructor's multiply/subtract rounding
        // for its paired x,y components and scalar z component.
        Vec3 u = b - a, v = c - a;
        _normal = Vec3(fmaf(-u.z, v.y, u.y * v.z),
                       fmaf(-u.x, v.z, u.z * v.x),
                       fmaf(u.x, v.y, -u.y * v.x)).normalized();
    }

    __host__ __device__ Vec3 center() const { return (a + b + c) / 3.0f; }
    Vec3 normal() const { return _normal; }

    __host__ __device__ val_t area() const {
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
        int workers = std::min(omp_get_max_threads(), std::max(2, int(faces.size() / 1024)));
        #pragma omp parallel for schedule(static) num_threads(workers)
        for (size_t i = 0; i < faces.size(); ++i) {
            const auto& face = faces[i];
            triangles[i] = Triangle(vertices[face[2]], vertices[face[1]], vertices[face[0]]);
        }
    }
};

// ============================================================================

static void checkCuda(cudaError_t status, const char* call) {
    if (status != cudaSuccess) {
        fprintf(stderr, "%s failed: %s\n", call, cudaGetErrorString(status));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}
#define CUDA(call) checkCuda((call), #call)

template<class T>
struct DeviceBuffer {
    T* data;
    explicit DeviceBuffer(size_t count) {
        CUDA(cudaMalloc(&data, std::max<size_t>(1, count) * sizeof(T)));
    }
    explicit DeviceBuffer(const std::vector<T>& src) : DeviceBuffer(src.size()) {
        upload(src.data(), src.size());
    }
    void upload(const T* src, size_t count) {
        CUDA(cudaMemcpy(data, src, count * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

// Depth-first layout. A missed box skips its entire subtree without a stack.
struct Node {
    Vec3 center, halfExtent;
    int next, begin, end;
    // Check if a ray intersects this node's bounding box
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

void flatten(const Octree& tree, std::vector<Node>& nodes, std::vector<int>& ids) {
    int index = nodes.size();
    int begin = ids.size();
    ids.insert(ids.end(), tree.triangleIndices.begin(), tree.triangleIndices.end());
    nodes.push_back({tree.center, tree.halfExtent, 0, begin, int(ids.size())});
    for (const auto& child : tree.children)
        if (child) flatten(*child, nodes, ids);
    nodes[index].next = nodes.size();
}

__device__ val_t rayTriangleIntersect(const Vec3& orig, const Vec3& dir,
                            const Vec3& v0, const Vec3& v1, const Vec3& v2) {
    Vec3 e1 = v1 - v0;
    Vec3 e2 = v2 - v0;
    Vec3 pvec = dir.cross(e2);
    val_t det = e1.dot(pvec);

    if (std::abs(det) < EPSILON) return 0.0f;

    val_t invDet = 1.0f / det;
    Vec3 tvec = orig - v0;
    val_t u = tvec.dot(pvec) * invDet;
    if (u < 0.0f || u > 1.0f) return 0.0f;

    Vec3 qvec = tvec.cross(e1);
    val_t v = dir.dot(qvec) * invDet;
    if (v < 0.0f || u + v > 1.0f) return 0.0f;

    return e2.dot(qvec) * invDet;
}

// ============================================================================

struct Scene {
    const Triangle* triangles;
    const Node* nodes;
    const int* ids;

    __device__ bool blocked(Vec3 a, Vec3 b, int i, int j, float length) const {
        Vec3 dir = (b - a) / length;
        for (int k = 0; k < nodes[0].next;) {
            const Node& node = nodes[k];
            if (!node.rayIntersectsBox(a, b)) {
                k = node.next;
                continue;
            }
            for (int p = node.begin; p < node.end; ++p) {
                int id = ids[p];
                if (id == i || id == j) continue;
                const Triangle& tri = triangles[id];
                float d = rayTriangleIntersect(a, dir, tri.a, tri.b, tri.c);
                if (d > EPSILON && d < length - EPSILON) return true;
            }
            ++k;
        }
        return false;
    }
};

// MT19937 recurrence. Checkpoint the untempered stream so GPU blocks can
// expand independent intervals with exactly the original seed and draw order.
constexpr int MT = 624;
constexpr int interval = MT * 16;
struct Generator {
    uint32_t words[MT];
    Generator() {
        words[0] = 42;
        for (unsigned i = 1; i < MT; ++i)
            words[i] = 1812433253u * (words[i-1] ^ (words[i-1] >> 30)) + i;
    }
    __host__ __device__ static uint32_t twist(uint32_t a, uint32_t b, uint32_t c) {
        uint32_t y = (a & 0x80000000u) | (b & 0x7fffffffu);
        return c ^ (y >> 1) ^ ((0u - (y & 1u)) & 0x9908b0dfu);
    }
    void advance(size_t cycles) {
        for (size_t r = 0; r < cycles; ++r) {
            #pragma omp simd
            for (int k = 0; k < 227; ++k)
                words[k] = twist(words[k], words[k+1], words[k+397]);
            #pragma omp simd
            for (int k = 227; k < 454; ++k)
                words[k] = twist(words[k], words[k+1], words[k-227]);
            #pragma omp simd
            for (int k = 454; k < 623; ++k)
                words[k] = twist(words[k], words[k+1], words[k-227]);
            words[623] = twist(words[623], words[0], words[396]);
        }
    }

    // Jump to a distant rank's first cycle without generating the prefix.
    // MT19937 is linear over GF(2). For the one-word shift x and
    // P = x^624 + x^397, eliminating the 32 bit planes of twist gives
    // 1 + P^32/x^31 + sum_b a_b P^(31-b)/x^(30-b), a = 0x9908b0df.
    void seek(size_t cycles) {
        if (cycles < 10000) {
            advance(cycles);
            return;
        }
        constexpr int degree = 19937;
        std::vector<unsigned char> polynomial(degree + 1);
        polynomial[0] = 1;
        for (int p = 1; p <= 32; ++p) {
            if (p < 32 && !(0x9908b0dfu & (1u << (31-p)))) continue;
            // Odd binomial coefficients are the submasks of p.
            for (int i = 0; i <= p; ++i)
                if ((i & p) == i) polynomial[396*p + 227*i + 1] ^= 1;
        }
        std::vector<int> terms;
        for (int i = 0; i < degree; ++i)
            if (polynomial[i]) terms.push_back(i);

        // Binary exponentiation of x modulo the characteristic polynomial.
        // Its next highest term is over 64 positions below the leading one,
        // so an entire word of high coefficients can be reduced at once.
        constexpr int width = (degree + 63) / 64;
        std::array<uint64_t, 2 * width + 1> bits{};
        bits[0] = 1;
        uint64_t distance = (cycles - 1) * MT;
        for (int k = 63 - __builtin_clzll(distance); k >= 0; --k) {
            int shift = (distance >> k) & 1;
            for (int w = width - 1; w >= 0; --w) {
                uint64_t v = bits[w];
                bits[2*w] = bits[2*w+1] = 0;
                while (v) {
                    int bit = 2 * __builtin_ctzll(v) + shift;
                    bits[2*w + bit/64] |= uint64_t(1) << (bit%64);
                    v &= v-1;
                }
            }
            for (int w = width - 1; w >= 0; --w) {
                int high = degree + 64*w;
                int s = high % 64;
                uint64_t v = (bits[high/64] >> s) | (bits[high/64+1] << (64-s));
                if (!v) continue;
                bits[high/64] ^= v << s;
                bits[high/64+1] ^= v >> (64-s);
                for (int t : terms) {
                    int j = w + t/64;
                    bits[j] ^= v << (t%64);
                    if (t%64) bits[j+1] ^= v >> (64-t%64);
                }
            }
        }
        // The first twist removes the unused bits of the seed state.
        std::vector<uint32_t> stream(degree + MT);
        for (int i = 0; i < degree + MT; i += MT) {
            advance(1);
            std::copy_n(words, std::min(MT, degree + MT - i), stream.data() + i);
        }
        std::fill_n(words, MT, 0u);
        for (int i = 0; i < degree; ++i) {
            if ((bits[i/64] >> (i%64)) & 1) {
                #pragma omp simd
                for (int j = 0; j < MT; ++j) words[j] ^= stream[i+j];
            }
        }
    }
};

__global__ void randomStream(const uint32_t* seeds, float* draws) {
    __shared__ uint32_t words[MT];
    int lane = threadIdx.x;
    for (int k = lane; k < MT; k += 208)
        words[k] = seeds[blockIdx.x * MT + k];
    __syncthreads();
    for (int offset = 0; offset < interval; offset += 208) {
        int k = (offset % MT) + lane;
        uint32_t x = Generator::twist(words[k], words[(k+1)%MT], words[(k+397)%MT]);
        __syncthreads();
        words[k] = x;
        __syncthreads();
        x ^= x >> 11;
        x ^= (x << 7) & 0x9d2c5680u;
        x ^= (x << 15) & 0xefc60000u;
        x ^= x >> 18;
        draws[blockIdx.x * interval + offset + lane] =
            fminf(float(x) * 0x1p-32f, 0x1.fffffep-1f);
    }
}

__device__ Vec3 samplePoint(const Triangle& t, float u, float v) {
    if (u + v > ONE) {
        u = ONE - u;
        v = ONE - v;
    }
    Vec3 ab = t.b - t.a, ac = t.c - t.a;
    return {fmaf(ac.x, v, fmaf(ab.x, u, t.a.x)),
            fmaf(ac.y, v, fmaf(ab.y, u, t.a.y)),
            fmaf(ac.z, v, fmaf(ab.z, u, t.a.z))};
}

struct Group {
    unsigned mask, offset;
};

struct Matrix {
    float* weights;
    unsigned char* delay; // The diameter is 20 and the wave speed is 0.5.
    int n, first, rows;
};

// Half a warp traces the 16 rays for one directed pair.
__global__ void factors(Scene scene, Matrix m, const Group* groups, const float* draws,
                        int start, int count, unsigned long long* nonzero, int* minDelay) {
    int pair = (blockIdx.x * blockDim.x + threadIdx.x) / NUM_RAYS;
    int lane = threadIdx.x % NUM_RAYS;
    float value = 0;
    int row = start + pair / m.n;
    int i = m.first + row, j = pair % m.n;
    int delay = 0;
    if (pair < count) {
        Group g = groups[pair / 32];
        unsigned bit = 1u << (pair % 32);
        if (g.mask & bit) {
            int index = g.offset + __popc(g.mask & (bit - 1));
            float4 uv = reinterpret_cast<const float4*>(draws)[index * NUM_RAYS + lane];
            const Triangle& a = scene.triangles[i];
            const Triangle& b = scene.triangles[j];
            Vec3 p = samplePoint(a, uv.x, uv.y);
            Vec3 q = samplePoint(b, uv.z, uv.w);
            Vec3 v = q - p;
            float d2 = v.squaredNorm(), d = sqrtf(d2);
            float ci = v.dot(a._normal) / d, cj = (-v).dot(b._normal) / d;
            if (d2 >= EPSILON && ci > ZERO && cj > ZERO && !scene.blocked(p, q, i, j, d))
                value = (ci * cj) / (PI * d2);
            delay = int(ceilf((a.center() - b.center()).norm() * INV_WAVE_SPEED));
        }
    }
    __shared__ float contributions[128];
    contributions[threadIdx.x] = value;
    __syncwarp();
    if (lane == 0 && pair < count) {
        float sum = ZERO;
        #pragma unroll
        for (int k = 0; k < NUM_RAYS; ++k) sum += contributions[threadIdx.x + k];
        float kij = sum * INV_NUM_RAYS;
        size_t pos = size_t(j) * m.rows + row;
        m.weights[pos] = fminf(kij * scene.triangles[j].area(), ONE);
        m.delay[pos] = delay;
        if (delay) atomicMin(minDelay, delay);
        value = kij;
    }
    int hits = __syncthreads_count(lane == 0 && value > EPSILON);
    if (!threadIdx.x && hits) {
        atomicAdd(nonzero, static_cast<unsigned long long>(hits));
    }
}

struct Partition {
    int rank, size, first, rows;
    std::vector<int> counts, offsets;

    Partition(int n, int rank, int size) : rank(rank), size(size), counts(size), offsets(size) {
        for (int r = 0; r < size; ++r) {
            offsets[r] = int(int64_t(n) * r / size);
            counts[r] = int(int64_t(n) * (r+1) / size) - offsets[r];
        }
        first = offsets[rank];
        rows = counts[rank];
    }
};

unsigned long long precompute(const std::vector<Triangle>& triangles, Matrix m, int rank, int& window) {
    Octree tree;
    tree.build(triangles);
    std::vector<Node> nodes;
    std::vector<int> ids;
    flatten(tree, nodes, ids);
    DeviceBuffer<Node> boxes(nodes);
    DeviceBuffer<int> indices(ids);
    DeviceBuffer<Triangle> mesh(triangles);
    Scene scene{mesh.data, boxes.data, indices.data};

    // Pack the culling decisions. Only surviving pairs consume random numbers.
    size_t pairs = size_t(m.rows) * m.n;
    std::vector<Group> groups((pairs + 31) / 32);
    uint64_t active = 0;
    int workers = std::min(omp_get_max_threads(), std::clamp(int(pairs / 65536), 2, 32));
    #pragma omp parallel for reduction(+:active) schedule(static) num_threads(workers)
    for (size_t g = 0; g < groups.size(); ++g) {
        unsigned mask = 0;
        int i = m.first + g * 32 / m.n, j = g * 32 % m.n;
        for (int k = 0; k < 32 && i < m.first + m.rows; ++k) {
            if (i != j && triangles[i]._normal.dot(triangles[j]._normal) <= 0.99f)
                mask |= 1u << k;
            if (++j == m.n) { ++i; j = 0; }
        }
        groups[g].mask = mask;
        active += __builtin_popcount(mask);
    }
    uint64_t preceding = 0;
    MPI_Exscan(&active, &preceding, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    if (!rank) preceding = 0;
    Generator rng;
    rng.seek(preceding * 64 / MT);
    int skip = preceding * 64 % MT;

    // Limit temporary random data to about 128 MiB regardless of mesh size.
    int batchRows = std::min(m.rows, (524288 / m.n) & ~3);
    int capacity = batchRows * m.n;
    int blocks = (capacity * 64 + 2 * interval - 1) / interval;
    DeviceBuffer<Group> masks((capacity + 31) / 32);
    DeviceBuffer<float> draws(blocks * interval);
    DeviceBuffer<uint32_t> seeds(blocks * MT);
    std::vector<uint32_t> checkpoints(blocks * MT);
    DeviceBuffer<int> minDelay(1);
    window = 40;
    minDelay.upload(&window, 1);
    DeviceBuffer<unsigned long long> counter(1);
    CUDA(cudaMemset(counter.data, 0, sizeof(unsigned long long)));
    for (int start = 0; start < m.rows; start += batchRows) {
        int count = std::min(batchRows, m.rows - start) * m.n;
        Group* batch = groups.data() + size_t(start) * m.n / 32;
        int groupCount = (count + 31) / 32;
        int valid = 0;
        for (int g = 0; g < groupCount; ++g) {
            batch[g].offset = valid;
            valid += __builtin_popcount(batch[g].mask);
        }
        int end = skip + valid * 64;
        int chunks = (end + interval - 1) / interval;
        for (int b = 0; b < chunks; ++b) {
            memcpy(checkpoints.data() + b * MT, rng.words, sizeof(rng.words));
            rng.advance(std::min(interval, end - b * interval) / MT);
        }
        masks.upload(batch, groupCount);
        if (chunks) {
            seeds.upload(checkpoints.data(), chunks * MT);
            randomStream<<<chunks, 208>>>(seeds.data, draws.data);
            CUDA(cudaGetLastError());
        }
        factors<<<(count + 7) / 8, 128>>>(scene, m, masks.data, draws.data + skip,
                                         start, count, counter.data, minDelay.data);
        CUDA(cudaGetLastError());
        skip = end % MT;
    }
    CUDA(cudaMemcpy(&window, minDelay.data, sizeof(int), cudaMemcpyDeviceToHost));
    MPI_Allreduce(MPI_IN_PLACE, &window, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    unsigned long long local, total = 0;
    CUDA(cudaMemcpy(&local, counter.data, sizeof(local), cudaMemcpyDeviceToHost));
    MPI_Reduce(&local, &total, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    return total;
}

// Transposed local matrices keep adjacent receivers coalesced. Accumulate in
// ascending emitter order to preserve rounding across different rank counts.
__global__ void propagate(Matrix m, float* history, float* packed, int start, int batch,
                         int source, int timeOff, float rho) {
    int t = start + blockIdx.y;
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m.rows) return;
    float sum = ZERO;
    #pragma unroll 8
    for (int j = 0; j < m.n; ++j) {
        size_t pos = size_t(j) * m.rows + row;
        int tau = m.delay[pos];
        if (tau && tau <= t) {
            float rad = history[size_t(t - tau) * m.n + j];
            if (rad > ZERO) sum += m.weights[pos] * rad;
        }
    }
    int i = row + m.first;
    float result = fmaf(rho, sum, float(i == source && t < timeOff));
    if (packed) packed[i * batch + blockIdx.y] = result;
    else history[size_t(t) * m.n + i] = result;
}

__global__ void unpack(const float* packed, float* history, int n, int batch) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) history[blockIdx.y * n + i] = packed[i * batch + blockIdx.y];
}

// No active edge can read a value produced within the same delay window.
// Exchange a whole window in one collective, using pinned host memory so
// ordinary MPI implementations work without CUDA-aware transport.
void runSimulation(Matrix m, const Partition& part, float* history, int steps, int source,
                   float rho, int window) {
    float* staging = nullptr;
    DeviceBuffer<float> packed(part.size > 1 ? window * m.n : 0);
    std::vector<int> counts(part.size), offsets(part.size);
    if (part.size > 1) CUDA(cudaMallocHost(&staging, window * m.n * sizeof(float)));
    for (int t = 0; t < steps; t += window) {
        int batch = std::min(window, steps - t);
        if (m.rows) {
            dim3 grid((m.rows + 63) / 64, batch);
            propagate<<<grid, 64>>>(m, history, staging ? packed.data : nullptr, t, batch,
                                    source, steps / 2, rho);
            CUDA(cudaGetLastError());
        }
        if (staging) {
            for (int r = 0; r < part.size; ++r) {
                counts[r] = batch * part.counts[r];
                offsets[r] = batch * part.offsets[r];
            }
            int offset = m.first * batch;
            CUDA(cudaMemcpy(staging + offset, packed.data + offset, m.rows * batch * sizeof(float),
                            cudaMemcpyDeviceToHost));
            MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_FLOAT, staging, counts.data(),
                           offsets.data(), MPI_FLOAT, MPI_COMM_WORLD);
            packed.upload(staging, m.n * batch);
            dim3 grid((m.n + 255) / 256, batch);
            unpack<<<grid, 256>>>(packed.data, history + size_t(t) * m.n, m.n, batch);
            CUDA(cudaGetLastError());
        }
    }
    CUDA(cudaDeviceSynchronize());
    if (staging) CUDA(cudaFreeHost(staging));
}

// Lags are independent. Compare equal correlations by earliest lag, including
// the all-zero case, just like the sequential strict-greater comparison.
__global__ void correlate(const float* history, int n, int steps, int source, int first,
                          float* distances, int* energy) {
    int i = first + blockIdx.x;
    int lane = threadIdx.x;
    float best = ZERO;
    int lag = 0;
    bool received = false;
    for (int t = lane; t < steps; t += blockDim.x) {
        float sum = ZERO;
        received |= history[size_t(t) * n + i] > EPSILON;
        for (int k = 0; k < steps - t; ++k)
            sum += history[size_t(k) * n + source] * history[size_t(k+t) * n + i];
        if (sum > best) { best = sum; lag = t; }
    }
    __shared__ float scores[128];
    __shared__ int lags[128];
    scores[lane] = best;
    lags[lane] = lag;
    int any = __syncthreads_or(received);
    for (int stride = blockDim.x / 2; stride; stride /= 2) {
        if (lane < stride) {
            int other = lane + stride;
            if (scores[other] > scores[lane] ||
                (scores[other] == scores[lane] && lags[other] < lags[lane])) {
                scores[lane] = scores[other];
                lags[lane] = lags[other];
            }
        }
        __syncthreads();
    }
    if (!lane) {
        distances[blockIdx.x] = WAVE_SPEED * lags[0];
        if (any) atomicAdd(energy, 1);
    }
}

struct SimulationState {
    size_t numTriangles, numTimesteps, sourceIndex;
    std::vector<float> distances;
    unsigned long long nonZeroKij;
    int receivedEnergy;
};

void computeDistances(SimulationState& state, const Partition& p, const float* history) {
    DeviceBuffer<float> distances(p.rows);
    DeviceBuffer<int> energy(1);
    CUDA(cudaMemset(energy.data, 0, sizeof(int)));
    std::vector<float> local(p.rows);
    if (p.rows) {
        correlate<<<p.rows, 128>>>(history, state.numTriangles, state.numTimesteps,
                                   state.sourceIndex, p.first, distances.data, energy.data);
        CUDA(cudaGetLastError());
        CUDA(cudaMemcpy(local.data(), distances.data, p.rows * sizeof(float), cudaMemcpyDeviceToHost));
    }
    int received;
    CUDA(cudaMemcpy(&received, energy.data, sizeof(int), cudaMemcpyDeviceToHost));
    MPI_Reduce(&received, &state.receivedEnergy, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    if (!p.rank) state.distances.resize(state.numTriangles);
    MPI_Gatherv(local.data(), p.rows, MPI_FLOAT, state.distances.data(), p.counts.data(),
                p.offsets.data(), MPI_FLOAT, 0, MPI_COMM_WORLD);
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
    printf("  Non-zero form factors: %llu/%zu (%.2f%%)\n",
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

int benchmark(int argc, char** argv, int rank, int size) {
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

    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
    int localRank, devices;
    MPI_Comm_rank(local, &localRank);
    MPI_Comm_free(&local);
    CUDA(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "Rank %d has no CUDA device.\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (timesteps < 0) {
        if (!rank) fprintf(stderr, "The timestep count must be nonnegative.\n");
        return 1;
    }
    CUDA(cudaSetDevice(localRank % devices));
    if (!rank) {
        printf("Room Response Simulation Benchmark\n");
        printf("===================================\n");
        printf("Target triangles: %d (using %d subdivisions)\n", targetTriangles, subdivisions);
        printf("Timesteps: %d\nSource triangle: %d\nReflectivity: %.2f\n", timesteps, sourceIdx, reflectivity);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    IcosphereMesh mesh(subdivisions, 10.0f);
    int count = mesh.triangles.size();
    Partition p(count, rank, size);
    SimulationState state{};
    state.numTriangles = count;
    state.numTimesteps = timesteps;
    state.sourceIndex = size_t(sourceIdx) % count;
    DeviceBuffer<float> weights(size_t(p.rows) * count);
    DeviceBuffer<unsigned char> delay(size_t(p.rows) * count);
    DeviceBuffer<float> history(size_t(timesteps) * count);
    Matrix m{weights.data, delay.data, count, p.first, p.rows};
    if (!rank) printf("Generated icosphere mesh with %d triangles\n", count);
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    int window;
    state.nonZeroKij = precompute(mesh.triangles, m, rank, window);
    MPI_Barrier(MPI_COMM_WORLD);
    double pre = MPI_Wtime();
    runSimulation(m, p, history.data, timesteps, state.sourceIndex, reflectivity, window);
    double sim = MPI_Wtime();
    computeDistances(state, p, history.data);
    double dist = MPI_Wtime();
    double localDuration = dist - start, maxDuration = 0;
    MPI_Reduce(&localDuration, &maxDuration, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank) return 0;
    double preDuration = (pre-start)*1000, simDuration = (sim-pre)*1000, distDuration = (dist-sim)*1000;
    printf("Precomputation time: %.3f ms\n", preDuration);
    printf("Simulation time: %.3f ms\n", simDuration);
    printf("Distance computation time: %.3f ms\n", distDuration);

    // Total time
    double totalTime = maxDuration * 1000;
    printf("Total computation time: %.3f ms\n", totalTime);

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

    // Aggregate storage for the persistent simulation matrices
    size_t memKij = n * n * sizeof(val_t);
    size_t memTau = n * n * sizeof(unsigned char);
    size_t memRad = size * t * n * sizeof(val_t);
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
        if (!validateResults(state)) {
            return 1;
        }
    }

    return 0;
}

int main(int argc, char** argv) {
    int provided, rank, size;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int result = benchmark(argc, argv, rank, size);
    MPI_Bcast(&result, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return result;
}

