/**
 * Room Response Simulation Benchmark
 * 
 * This is a CUDA implementation of room impulse response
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
constexpr float ROOM_RADIUS = 10.0f;
constexpr unsigned MAX_DELAY = 2 * ROOM_RADIUS * INV_WAVE_SPEED;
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

};

// Store the octree in preorder. A miss skips the entire subtree without
// a per-thread traversal stack.
struct Node {
    Vec3 center, halfExtent;
    unsigned next, begin, end;

    __device__ bool intersects(Vec3 mid, Vec3 d, Vec3 ad) const {
        Vec3 c = mid - center;
        if (fabsf(c.x) > halfExtent.x + ad.x ||
            fabsf(c.y) > halfExtent.y + ad.y ||
            fabsf(c.z) > halfExtent.z + ad.z) return false;
        Vec3 cross = d.cross(c);
        return fabsf(cross.x) <= halfExtent.y * ad.z + halfExtent.z * ad.y + EPSILON &&
               fabsf(cross.y) <= halfExtent.z * ad.x + halfExtent.x * ad.z + EPSILON &&
               fabsf(cross.z) <= halfExtent.x * ad.y + halfExtent.y * ad.x + EPSILON;
    }
};

void flatten(const Octree& tree, std::vector<Node>& nodes, std::vector<unsigned>& indices) {
    unsigned index = nodes.size();
    unsigned begin = indices.size();
    indices.insert(indices.end(), tree.triangleIndices.begin(), tree.triangleIndices.end());
    nodes.push_back({tree.center, tree.halfExtent, 0, begin, unsigned(indices.size())});
    for (const auto& child : tree.children)
        if (child) flatten(*child, nodes, indices);
    nodes[index].next = nodes.size();
}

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
// CUDA storage and visibility
// ============================================================================

void check(cudaError_t result) {
    if (result != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(result));
        std::exit(EXIT_FAILURE);
    }
}

template<class T>
struct Buffer {
    T* data = nullptr;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(data); }
    void allocate(size_t n) {
        if (n) check(cudaMalloc(&data, n * sizeof(T)));
    }
    void upload(const std::vector<T>& src) {
        allocate(src.size());
        check(cudaMemcpy(data, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
};

struct Scene {
    const Triangle* triangles;
    const Node* nodes;
    const unsigned* indices;
};

__device__ val_t rayTriangleIntersect(const Vec3& orig, const Vec3& dir,
                            const Vec3& v0, const Vec3& v1, const Vec3& v2) {
    Vec3 e1 = v1 - v0;
    Vec3 e2 = v2 - v0;
    Vec3 pvec = dir.cross(e2);
    val_t det = e1.dot(pvec);

    if (std::abs(det) < EPSILON) return -ONE;

    val_t invDet = 1.0f / det;
    Vec3 tvec = orig - v0;
    val_t u = tvec.dot(pvec) * invDet;
    if (u < 0.0f || u > 1.0f) return -ONE;

    Vec3 qvec = tvec.cross(e1);
    val_t v = dir.dot(qvec) * invDet;
    if (v < 0.0f || u + v > 1.0f) return -ONE;

    return e2.dot(qvec) * invDet;
}

// ============================================================================
// Visibility Testing (Octree-accelerated)
// ============================================================================

__device__ bool blocked(Scene scene, Vec3 from, Vec3 delta, float length,
                        unsigned i, unsigned j) {
    Vec3 dir = delta / length;
    Vec3 d = delta * 0.5f;
    Vec3 mid = from + d;
    Vec3 ad(fabsf(d.x), fabsf(d.y), fabsf(d.z));
    for (unsigned k = 0; k < scene.nodes[0].next;) {
        Node node = scene.nodes[k];
        if (!node.intersects(mid, d, ad)) {
            k = node.next;
            continue;
        }
        for (unsigned p = node.begin; p < node.end; ++p) {
            unsigned idx = scene.indices[p];
            if (idx == i || idx == j) continue;
            const Triangle& tri = scene.triangles[idx];
            float dist = rayTriangleIntersect(from, dir, tri.a, tri.b, tri.c);
            if (dist > EPSILON && dist < length - EPSILON) return true;
        }
        ++k;
    }
    return false;
}

// MT19937 has a single ordered stream. Advance its untempered state in
// vectorizable runs on the host and give each CUDA block a checkpoint.
// Only one state per 32 twists crosses the bus.
constexpr int MT_SIZE = 624;
constexpr int MT_STRIDE = 227;
constexpr int CHUNK = 32 * MT_SIZE;

__host__ __device__ unsigned twist(unsigned a, unsigned b, unsigned c) {
    unsigned x = (a & 0x80000000u) | (b & 0x7fffffffu);
    return c ^ (x >> 1) ^ ((0u - (x & 1u)) & 0x9908b0dfu);
}

struct Generator {
    unsigned state[MT_SIZE];
    unsigned offset = 0;

    Generator() {
        state[0] = 42;
        for (unsigned i = 1; i < MT_SIZE; ++i) {
            unsigned prev = state[i - 1];
            state[i] = 1812433253u * (prev ^ (prev >> 30)) + i;
        }
    }

    void advance() {
        for (int i = 0; i < MT_STRIDE; ++i)
            state[i] = twist(state[i], state[i+1], state[i+MT_SIZE-MT_STRIDE]);
        for (int i = MT_STRIDE; i < MT_SIZE-1; ++i)
            state[i] = twist(state[i], state[i+1], state[i-MT_STRIDE]);
        state[MT_SIZE-1] = twist(state[MT_SIZE-1], state[0], state[MT_SIZE-1-MT_STRIDE]);
    }

    void checkpoints(unsigned* dst, unsigned words) {
        words += offset;
        for (unsigned start = 0; start < words; start += MT_SIZE) {
            if (start % CHUNK == 0) {
                memcpy(dst, state, sizeof(state));
                dst += MT_SIZE;
            }
            if (start + MT_SIZE <= words) advance();
        }
        offset = words % MT_SIZE;
    }
};

__device__ float uniform(unsigned y) {
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= y >> 18;
    return fminf(float(y) * 0x1p-32f, 0x1.fffffep-1f);
}

constexpr int GROUP = MT_SIZE / 3; // Less than the shortest recurrence lag.
__global__ void generate(const unsigned* seeds, float* random) {
    __shared__ unsigned ring[MT_SIZE];
    int lane = threadIdx.x;
    for (int i = lane; i < MT_SIZE; i += GROUP)
        ring[i] = seeds[blockIdx.x * MT_SIZE + i];
    __syncthreads();
    #pragma unroll 3
    for (int base = 0; base < CHUNK; base += GROUP) {
        int i = (base + lane) % MT_SIZE;
        unsigned y = twist(ring[i], ring[(i+1) % MT_SIZE],
                           ring[(i+MT_SIZE-MT_STRIDE) % MT_SIZE]);
        __syncthreads();
        ring[i] = y;
        __syncthreads();
        random[blockIdx.x * CHUNK + base + lane] = uniform(y);
    }
}

struct Face {
    Vec3 center, normal;
    float area;
};

// One bit per directed pair. Prefix sums of the masks' populations give
// the exact stream position even when whole runs of pairs are culled.
__global__ void delays(const Face* faces, unsigned n, size_t count,
                       unsigned char* tau, unsigned* masks, unsigned* minDelay) {
    size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    unsigned delay = MAX_DELAY;
    bool active = false;
    if (k < count) {
        unsigned i = k / n, j = k % n;
        Face a = faces[i], b = faces[j];
        active = i != j && a.normal.dot(b.normal) <= 0.99f;
        float dist = (a.center - b.center).norm();
        // Inactive pairs have zero weight. Give them a safe history
        // index even when several independent time planes run together.
        if (active) delay = __float2uint_ru(dist * INV_WAVE_SPEED);
        tau[size_t(j)*n+i] = delay;
    }
    unsigned mask = __ballot_sync(0xffffffff, active);
    for (int d = 16; d; d >>= 1)
        delay = min(delay, __shfl_down_sync(0xffffffff, delay, d));
    if (k < count && k % 32 == 0) {
        masks[k/32] = mask;
        atomicMin(minDelay, delay);
    }
}

__device__ Vec3 samplePoint(const Triangle& t, float u, float v, float& margin) {
    if (u + v > ONE) {
        u = ONE - u;
        v = ONE - v;
    }
    margin = fminf(margin, fminf(fminf(u, v), ONE - (u + v)));
    return t.a + (t.b - t.a) * u + (t.c - t.a) * v;
}

__device__ float contribution(Scene scene, unsigned i, unsigned j, float4 r) {
    const Triangle& a = scene.triangles[i];
    const Triangle& b = scene.triangles[j];
    float margin = ONE;
    Vec3 from = samplePoint(a, r.x, r.y, margin);
    Vec3 to = samplePoint(b, r.z, r.w, margin);
    Vec3 v = to - from;
    float d2 = v.squaredNorm();
    if (d2 < EPSILON) return ZERO;
    float length = sqrtf(d2);
    float ci = v.dot(a._normal) / length;
    float cj = (-v).dot(b._normal) / length;
    if (ci <= ZERO || cj <= ZERO) return ZERO;

    // The generated icosphere is convex. A chord between face interiors
    // cannot hit another face. Retain the intersection test near edges,
    // where rounding a sampled point can put it on a neighboring face.
    if (margin < 0.0001f && blocked(scene, from, v, length, i, j)) return ZERO;
    return (ci * cj) / (PI * d2);
}

constexpr unsigned RAY_THREADS = 256;
constexpr unsigned PAIRS = RAY_THREADS / NUM_RAYS;
__global__ void factors(Scene scene, const Face* faces, unsigned n, size_t first,
                        unsigned count, const unsigned* masks, const unsigned* offsets,
                        const float* random, float* weights, unsigned* nonzero) {
    __shared__ float samples[RAY_THREADS];
    unsigned k = blockIdx.x * PAIRS + threadIdx.x / NUM_RAYS;
    unsigned ray = threadIdx.x % NUM_RAYS;
    if (k >= count) return;
    unsigned mask = masks[k / 32];
    unsigned bit = 1u << (k % 32);
    size_t pair = first + k;
    unsigned i = pair / n, j = pair % n;
    float value = ZERO;
    if (mask & bit) {
        unsigned rank = offsets[k / 32] + __popc(mask & (bit - 1));
        const float* r = random + 4 * (rank * NUM_RAYS + ray);
        value = contribution(scene, i, j, make_float4(r[0], r[1], r[2], r[3]));
    }
    samples[threadIdx.x] = value;
    __syncthreads();
    if (ray == 0) {
        float sum = ZERO;
        #pragma unroll
        for (int r = 0; r < NUM_RAYS; ++r) sum += samples[threadIdx.x + r];
        float kij = sum * INV_NUM_RAYS;
        // Transpose for adjacent receiver threads and fold in emitter area.
        weights[size_t(j)*n+i] = fminf(kij * faces[j].area, ONE);
        if (kij > EPSILON) atomicAdd(nonzero, 1u);
    }
}

struct SimulationState {
    size_t numTriangles, numTimesteps, sourceIndex;
    float reflectivity;
    Buffer<Triangle> triangles;
    Buffer<Node> nodes;
    Buffer<unsigned> indices;
    Buffer<Face> faces;
    Buffer<float> weights, radiosity;
    Buffer<unsigned char> tau;
    std::vector<float> distances;
    unsigned minDelay = MAX_DELAY;
    size_t nonZeroKij = 0;
    int receivedEnergy = 0;
};

void initializeSimulation(SimulationState& state, int subdivisions, size_t timesteps,
                          size_t sourceIdx, float reflectivity) {
    IcosphereMesh mesh(subdivisions, ROOM_RADIUS);
    size_t n = mesh.triangles.size();
    state.numTriangles = n;
    state.numTimesteps = timesteps;
    state.sourceIndex = sourceIdx % n;
    state.reflectivity = reflectivity;
    printf("Generated icosphere mesh with %zu triangles\n", n);
    printf("Building octree...\n");
    Octree tree;
    tree.build(mesh.triangles);
    std::vector<Node> nodes;
    std::vector<unsigned> indices;
    flatten(tree, nodes, indices);
    std::vector<Face> faces;
    for (const Triangle& tri : mesh.triangles)
        faces.push_back({tri.center(), tri.normal(), tri.area()});
    state.faces.upload(faces);
    state.triangles.upload(mesh.triangles);
    state.nodes.upload(nodes);
    state.indices.upload(indices);
    state.weights.allocate(n*n);
    // The room diameter is 20, so delays are at most 40 timesteps.
    state.tau.allocate(n*n);
    // Zero history for rays that have not arrived yet.
    state.radiosity.allocate(n*(timesteps+MAX_DELAY));
    check(cudaMemset(state.radiosity.data, 0, MAX_DELAY*n*sizeof(float)));
    state.distances.resize(n);
}

void computeFormFactors(SimulationState& state) {
    printf("Computing time delays (Tau)...\n");
    printf("Computing form factors (Kij)...\n");
    size_t n = state.numTriangles;
    unsigned batch = std::min<size_t>(n*n, 1u << 19);
    unsigned maxChunks = (batch * NUM_RAYS * 4 + MT_SIZE + CHUNK - 1) / CHUNK;
    Buffer<unsigned> masks, offsets, seeds, nonzero, minDelay;
    minDelay.allocate(1);
    check(cudaMemcpy(minDelay.data, &state.minDelay, sizeof(unsigned), cudaMemcpyHostToDevice));
    Buffer<float> random;
    masks.allocate((n*n + 31)/32);
    offsets.allocate((batch + 31)/32);
    seeds.allocate(maxChunks * MT_SIZE);
    random.allocate(maxChunks * CHUNK);
    std::vector<unsigned> totals((n*n + batch - 1)/batch);
    nonzero.allocate(totals.size());
    check(cudaMemset(nonzero.data, 0, totals.size()*sizeof(unsigned)));
    delays<<<(n*n+255)/256, 256>>>(state.faces.data, n, n*n, state.tau.data,
                                    masks.data, minDelay.data);
    std::vector<unsigned> hostMasks((n*n + 31)/32);
    check(cudaMemcpy(hostMasks.data(), masks.data, hostMasks.size()*sizeof(unsigned),
                     cudaMemcpyDeviceToHost));
    std::vector<unsigned> prefix((batch + 31)/32), checkpoints(maxChunks * MT_SIZE);
    Generator rng;
    Scene scene{state.triangles.data, state.nodes.data, state.indices.data};
    for (size_t first = 0; first < n*n; first += batch) {
        unsigned count = std::min<size_t>(batch, n*n - first);
        unsigned groups = (count + 31)/32;
        // Prepare the next checkpoint batch while the GPU traces this
        // stream's preceding batch. Copies and kernels use stream order.
        unsigned active = 0;
        for (unsigned k = 0; k < groups; ++k) {
            unsigned bits = hostMasks[first/32 + k];
            prefix[k] = active;
            active += __builtin_popcount(bits);
        }
        unsigned words = active * NUM_RAYS * 4;
        unsigned offset = rng.offset;
        unsigned chunks = (words + offset + CHUNK - 1) / CHUNK;
        rng.checkpoints(checkpoints.data(), words);
        check(cudaMemcpy(offsets.data, prefix.data(), groups*sizeof(unsigned), cudaMemcpyHostToDevice));
        if (chunks) {
            check(cudaMemcpy(seeds.data, checkpoints.data(), chunks*MT_SIZE*sizeof(unsigned),
                             cudaMemcpyHostToDevice));
            generate<<<chunks, GROUP>>>(seeds.data, random.data);
        }
        factors<<<(count+PAIRS-1)/PAIRS, RAY_THREADS>>>(
            scene, state.faces.data, n, first, count, masks.data + first/32, offsets.data,
            random.data + offset, state.weights.data, nonzero.data + first/batch);
        check(cudaGetLastError());
    }
    check(cudaMemcpy(totals.data(), nonzero.data, totals.size()*sizeof(unsigned),
                     cudaMemcpyDeviceToHost));
    for (unsigned total : totals) state.nonZeroKij += total;
    check(cudaMemcpy(&state.minDelay, minDelay.data, sizeof(unsigned), cudaMemcpyDeviceToHost));
}

// One thread per receiver. Adjacent lanes read consecutive weights and
// delays. Keep emitter order and round products before adding to the sum.
__global__ void propagate(unsigned n, unsigned start, unsigned source, unsigned timeOff,
                          float rho, const float* __restrict__ weights,
                          const unsigned char* __restrict__ tau, float* rad) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned t = start + blockIdx.y;
    float sum = ZERO;
    #pragma unroll 16
    for (unsigned j = 0; j < n; ++j) {
        size_t k = size_t(j)*n + i;
        float b = rad[size_t(t+MAX_DELAY-tau[k])*n+j];
        sum += __fmul_rn(weights[k], fmaxf(b, ZERO));
    }
    float emission = i == source && t < timeOff ? ONE : ZERO;
    rad[size_t(t+MAX_DELAY)*n+i] = rho * sum + emission;
}

void runSimulation(SimulationState& state) {
    printf("Running wave propagation simulation...\n");
    unsigned n = state.numTriangles;
    // No active path can carry energy between timesteps in the same launch.
    for (unsigned t = 0; t < state.numTimesteps; t += state.minDelay) {
        unsigned planes = std::min<unsigned>(state.minDelay, state.numTimesteps - t);
        propagate<<<dim3((n+31)/32, planes), 32>>>(
            n, t, state.sourceIndex, state.numTimesteps/2, state.reflectivity,
            state.weights.data, state.tau.data, state.radiosity.data);
    }
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
}

// Each warp covers adjacent receivers for one lag. Reduce across lags
// with strict comparisons so ties always select the earliest delay.
__global__ void correlate(unsigned n, unsigned steps, unsigned source,
                          const float* rad, float* distances, unsigned* received) {
    __shared__ float maxima[8][32];
    __shared__ unsigned lags[8][32];
    unsigned x = threadIdx.x, y = threadIdx.y;
    unsigned i = blockIdx.x * 32 + x;
    float best = ZERO;
    unsigned lag = 0;
    bool energy = false;
    if (i < n) {
        for (unsigned t = y; t < steps; t += 8) {
            float sum = ZERO;
            for (unsigned tt = t; tt < steps; ++tt) {
                float b = rad[size_t(tt)*n+i];
                float s = rad[size_t(tt-t)*n+source];
                sum += __fmul_rn(s, b);
                if (t == 0 && b > EPSILON) energy = true;
            }
            if (sum > best) {
                best = sum;
                lag = t;
            }
        }
    }
    maxima[y][x] = best;
    lags[y][x] = lag;
    __syncthreads();
    if (y == 0 && i < n) {
        for (int k = 1; k < 8; ++k) {
            float other = maxima[k][x];
            if (other > best || (other == best && lags[k][x] < lag)) {
                best = other;
                lag = lags[k][x];
            }
        }
        distances[i] = WAVE_SPEED * lag;
        if (energy) atomicAdd(received, 1u);
    }
}

void computeDistances(SimulationState& state) {
    printf("Computing distances via cross-correlation...\n");
    Buffer<float> distances;
    Buffer<unsigned> received;
    unsigned n = state.numTriangles;
    distances.allocate(n);
    received.allocate(1);
    check(cudaMemset(received.data, 0, sizeof(unsigned)));
    correlate<<<(n+31)/32, dim3(32,8)>>>(n, state.numTimesteps, state.sourceIndex,
                                         state.radiosity.data + MAX_DELAY*n, distances.data, received.data);
    check(cudaMemcpy(state.distances.data(), distances.data, n*sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(&state.receivedEnergy, received.data, sizeof(unsigned), cudaMemcpyDeviceToHost));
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
    int receivedEnergy = state.receivedEnergy;
    printf("  Triangles receiving energy: %d/%zu\n", receivedEnergy, state.numTriangles);

    if (receivedEnergy == 0) {
        printf("  ERROR: No triangles received energy - simulation failed\n");
        return false;
    }

    // Check Kij matrix (should have some non-zero entries)
    size_t nonZeroKij = state.nonZeroKij;
    printf("  Non-zero form factors: %zu/%zu (%.2f%%)\n",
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
            printUsage(argv[0]);
            return 0;
        } else {
            printf("Unknown option: %s\n", argv[i]);
            printUsage(argv[0]);
            return 1;
        }
    }

    if (timesteps < 0) {
        fprintf(stderr, "Timesteps must be non-negative.\n");
        return 1;
    }
    int subdivisions = getSubdivisionsForTriangleCount(targetTriangles);

    printf("Room Response Simulation Benchmark\n");
    printf("===================================\n");
    printf("Target triangles: %d (using %d subdivisions)\n", targetTriangles, subdivisions);
    printf("Timesteps: %d\n", timesteps);
    printf("Source triangle: %d\n", sourceIdx);
    printf("Reflectivity: %.2f\n", reflectivity);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");
    printf("\n");

    // Initialize
    SimulationState state;
    initializeSimulation(state, subdivisions, static_cast<size_t>(timesteps),
                         static_cast<size_t>(sourceIdx), reflectivity);

    printf("\n");

    // Precomputation
    auto startPre = std::chrono::high_resolution_clock::now();

    computeFormFactors(state);

    auto endPre = std::chrono::high_resolution_clock::now();
    auto preDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endPre - startPre).count();

    printf("Precomputation time: %ld ms\n", preDuration);
    printf("\n");

    // Simulation
    auto startSim = std::chrono::high_resolution_clock::now();

    runSimulation(state);

    auto endSim = std::chrono::high_resolution_clock::now();
    auto simDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endSim - startSim).count();

    printf("Simulation time: %ld ms\n", simDuration);
    printf("\n");

    // Distance computation
    auto startDist = std::chrono::high_resolution_clock::now();

    computeDistances(state);

    auto endDist = std::chrono::high_resolution_clock::now();
    auto distDuration = std::chrono::duration_cast<std::chrono::milliseconds>(endDist - startDist).count();

    printf("Distance computation time: %ld ms\n", distDuration);
    printf("\n");

    // Total time
    long totalTime = preDuration + simDuration + distDuration;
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
    size_t memRad = (t + MAX_DELAY) * n * sizeof(val_t);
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
