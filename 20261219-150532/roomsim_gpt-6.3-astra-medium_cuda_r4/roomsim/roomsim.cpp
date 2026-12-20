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
#include <cfloat>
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

    __host__ __device__ val_t dot(const Vec3& o) const { return fmaf(z, o.z, fmaf(x, o.x, y * o.y)); }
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

struct Node {
    Vec3 center, halfExtent;
    unsigned next, first, count;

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

// Depth-first layout lets each ray skip a missed subtree without a stack.
void flatten(const Octree& tree, std::vector<Node>& nodes, std::vector<unsigned>& indices) {
    size_t root = nodes.size();
    nodes.push_back({tree.center, tree.halfExtent, 0, unsigned(indices.size()),
                     unsigned(tree.triangleIndices.size())});
    indices.insert(indices.end(), tree.triangleIndices.begin(), tree.triangleIndices.end());
    for (const auto& child : tree.children)
        if (child) flatten(*child, nodes, indices);
    nodes[root].next = nodes.size();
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
// Random Number Generation
// ============================================================================

// Stream the untempered MT19937 recurrence in bounded batches. Its shortest
// dependency is 227 words, so consecutive outputs can be vectorized. The GPU
// tempers each word and converts it like uniform_real_distribution<float>.
struct Generator {
    unsigned history[624];

    Generator() {
        history[0] = 42;
        for (unsigned i = 1; i < 624; ++i) {
            unsigned prev = history[i - 1];
            history[i] = 1812433253u * (prev ^ (prev >> 30)) + i;
        }
    }

    void fill(unsigned* buffer, int words) {
        memcpy(buffer, history, sizeof(history));
        for (int i = 0; i < words; ++i) {
            unsigned y = (buffer[i] & 0x80000000u) | (buffer[i+1] & 0x7fffffffu);
            buffer[i+624] = buffer[i+397] ^ (y >> 1) ^ ((0u - (y & 1u)) & 0x9908b0dfu);
        }
        memcpy(history, buffer + words, sizeof(history));
    }
};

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

__device__ val_t rayTriangleIntersect(const Vec3& orig, const Vec3& dir,
                            const Vec3& v0, const Vec3& v1, const Vec3& v2) {
    Vec3 e1 = v1 - v0;
    Vec3 e2 = v2 - v0;
    Vec3 pvec = dir.cross(e2);
    val_t det = e1.dot(pvec);

    if (std::abs(det) < EPSILON) return FLT_MAX;

    val_t invDet = 1.0f / det;
    Vec3 tvec = orig - v0;
    val_t u = tvec.dot(pvec) * invDet;
    if (u < 0.0f || u > 1.0f) return FLT_MAX;

    Vec3 qvec = tvec.cross(e1);
    val_t v = dir.dot(qvec) * invDet;
    if (v < 0.0f || u + v > 1.0f) return FLT_MAX;

    return e2.dot(qvec) * invDet;
}


struct Scene {
    const Triangle* triangles;
    const Node* nodes;
    const unsigned* indices;

    __device__ bool blocked(Vec3 a, Vec3 b, Vec3 dir, float len, unsigned i, unsigned j) const {
        for (unsigned k = 1; k < nodes[0].next;) {
            const Node& node = nodes[k];
            if (!node.rayIntersectsBox(a, b)) {
                k = node.next;
                continue;
            }
            for (unsigned p = 0; p < node.count; ++p) {
                unsigned id = indices[node.first + p];
                if (id == i || id == j) continue;
                const Triangle& tri = triangles[id];
                float d = rayTriangleIntersect(a, dir, tri.a, tri.b, tri.c);
                if (d > EPSILON && d < len - EPSILON) return true;
            }
            ++k;
        }
        return false;
    }
};

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        exit(EXIT_FAILURE);
    }
}

template<class T>
struct DeviceBuffer {
    T* data = nullptr;
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { cudaFree(data); }

    void allocate(size_t count) {
        check(cudaMalloc(&data, count * sizeof(T)));
    }
    void upload(const std::vector<T>& src) {
        allocate(src.size());
        check(cudaMemcpy(data, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
};

struct SimulationState {
    size_t numTriangles, numTimesteps, sourceIndex;
    float reflectivity;
    std::vector<Triangle> triangles;
    std::vector<float> distances, radB;
    DeviceBuffer<Triangle> mesh;
    DeviceBuffer<Node> nodes;
    DeviceBuffer<unsigned> indices;
    DeviceBuffer<float> areas, weights, history, result;
    DeviceBuffer<unsigned char> delays;
    DeviceBuffer<unsigned long long> nonZero;

    size_t idxTN(size_t t, size_t i) const { return t * numTriangles + i; }
};

// The room diameter is 20. Zero padding before t=0 handles all delayed
// reads before the start of emission without a branch in the inner loop.
constexpr int maxDelay = 40;

void initializeSimulation(SimulationState& state, int subdivisions, size_t timesteps,
                          size_t sourceIdx, val_t reflectivity) {
    IcosphereMesh mesh(subdivisions, 10.0f);
    state.triangles = std::move(mesh.triangles);
    size_t n = state.numTriangles = state.triangles.size();
    state.numTimesteps = timesteps;
    state.sourceIndex = sourceIdx % n;
    state.reflectivity = reflectivity;
    printf("Generated icosphere mesh with %zu triangles\n", n);
    printf("Building octree...\n");
    Octree tree;
    tree.build(state.triangles);
    std::vector<Node> nodes;
    std::vector<unsigned> indices;
    flatten(tree, nodes, indices);
    state.nodes.upload(nodes);
    state.indices.upload(indices);
    state.mesh.upload(state.triangles);
    std::vector<float> areas(n);
    for (size_t i = 0; i < n; ++i) areas[i] = state.triangles[i].area();
    state.areas.upload(areas);
    state.weights.allocate(n*n);
    state.delays.allocate(n*n);
    state.history.allocate((timesteps + maxDelay)*n);
    state.nonZero.allocate(1);
    state.result.allocate(n);
    state.distances.resize(n);
    check(cudaMemset(state.history.data, 0, maxDelay*n*sizeof(float)));
    check(cudaMemset(state.weights.data, 0, n*n*sizeof(float)));
    check(cudaMemset(state.nonZero.data, 0, sizeof(unsigned long long)));
}

__global__ void timeDelays(const Triangle* mesh, unsigned char* delays, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < n && j < n) {
        float d = (mesh[i].center() - mesh[j].center()).norm();
        // The diagonal has zero weight. Give it a positive delay to avoid
        // reading a concurrently written value from the current timestep.
        delays[size_t(j)*n+i] = i == j ? 1 : __float2int_ru(d * INV_WAVE_SPEED);
    }
}

void computeTimeDelays(SimulationState& state) {
    printf("Computing time delays (Tau)...\n");
    int n = state.numTriangles;
    timeDelays<<<dim3((n+31)/32, (n+7)/8), dim3(32,8)>>>(state.mesh.data, state.delays.data, n);
    check(cudaGetLastError());
}

constexpr int blockSize = 128;
constexpr int pairsPerBlock = blockSize / NUM_RAYS;

__global__ void formFactors(Scene scene, const uint2* pairs, const uint4* words,
                            int count, int n, const float* areas, float* weights,
                            unsigned long long* nonZero) {
    __shared__ float contributions[blockSize];
    int lane = threadIdx.x;
    int pair = blockIdx.x * pairsPerBlock + lane / NUM_RAYS;
    if (pair >= count) return;
    uint2 ij = pairs[pair];
    const Triangle& a = scene.triangles[ij.x];
    const Triangle& b = scene.triangles[ij.y];
    uint4 r = words[blockIdx.x * blockSize + lane];
    Vec3 p = randomPointInTriangle(a, uniform(r.x), uniform(r.y));
    Vec3 q = randomPointInTriangle(b, uniform(r.z), uniform(r.w));
    Vec3 v = q - p;
    float d2 = v.squaredNorm();
    float d = sqrtf(d2);
    float ci = v.dot(a._normal) / d;
    float cj = (-v).dot(b._normal) / d;
    float sample = 0;
    if (d2 >= EPSILON && ci > 0 && cj > 0 && !scene.blocked(p,q,v/d,d,ij.x,ij.y))
        sample = (ci*cj) / (PI*d2);
    contributions[lane] = sample;
    __syncwarp(0xffffu << (lane & 16));
    if (lane % NUM_RAYS == 0) {
        float sum = 0;
        #pragma unroll
        for (int k = 0; k < NUM_RAYS; ++k) sum += contributions[lane+k];
        float kij = sum * INV_NUM_RAYS;
        if (kij > EPSILON) atomicAdd(nonZero, 1ULL);
        // Store emitter-major for coalesced reads across receivers.
        weights[size_t(ij.y)*n+ij.x] = fminf(kij * areas[ij.y], ONE);
    }
}

// Double buffering overlaps host generation, PCIe transfers and ray tracing.
struct Batch {
    cudaStream_t stream;
    uint2* pairs;
    unsigned* words;
    DeviceBuffer<uint2> devicePairs;
    DeviceBuffer<uint4> deviceWords;

    void init(int capacity) {
        check(cudaStreamCreate(&stream));
        check(cudaMallocHost(&pairs, capacity*sizeof(uint2)));
        check(cudaMallocHost(&words, (capacity*NUM_RAYS*4+624)*sizeof(unsigned)));
        devicePairs.allocate(capacity);
        deviceWords.allocate(capacity*NUM_RAYS);
    }
    ~Batch() {
        cudaStreamDestroy(stream);
        cudaFreeHost(pairs);
        cudaFreeHost(words);
    }
};

void computeFormFactors(SimulationState& state) {
    printf("Computing form factors (Kij)...\n");
    Scene scene{state.mesh.data, state.nodes.data, state.indices.data};
    unsigned n = state.numTriangles;
    int capacity = std::min<size_t>(size_t(n)*n, n >= 5120 ? 65536 : 4096);
    Generator rng;
    Batch batches[2];
    for (auto& batch : batches) batch.init(capacity);
    unsigned i = 0, j = 0, turn = 0;
    while (i < n) {
        Batch& batch = batches[turn++ % 2];
        check(cudaStreamSynchronize(batch.stream));
        int count = 0;
        // Only surviving pairs consume random numbers, in receiver-major order.
        while (i < n && count < capacity) {
            if (i != j && state.triangles[i]._normal.dot(state.triangles[j]._normal) <= 0.99f)
                batch.pairs[count++] = make_uint2(i,j);
            if (++j == n) {
                j = 0;
                ++i;
            }
        }
        if (!count) continue;
        rng.fill(batch.words, count*NUM_RAYS*4);
        check(cudaMemcpyAsync(batch.devicePairs.data, batch.pairs, count*sizeof(uint2),
                              cudaMemcpyHostToDevice, batch.stream));
        check(cudaMemcpyAsync(batch.deviceWords.data, batch.words+624, count*NUM_RAYS*sizeof(uint4),
                              cudaMemcpyHostToDevice, batch.stream));
        formFactors<<<(count+pairsPerBlock-1)/pairsPerBlock, blockSize, 0, batch.stream>>>(
            scene, batch.devicePairs.data, batch.deviceWords.data, count, n, state.areas.data,
            state.weights.data, state.nonZero.data);
        check(cudaGetLastError());
    }
    check(cudaDeviceSynchronize());
    printf("  Progress: %u/%u triangles\n", n, n);
}

__global__ void propagate(float* current, const float* __restrict__ weights,
                          const unsigned char* __restrict__ delays, int n, int source, float rho) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float sum = 0;
    // Keep the original accumulation order even when many emitters contribute.
    #pragma unroll 8
    for (int j = 0; j < n; ++j) {
        size_t pos = size_t(j)*n+i;
        float rad = current[j - int(delays[pos])*n];
        sum += __fmul_rn(weights[pos], fmaxf(0.0f, rad));
    }
    current[i] = rho * sum + float(i == source);
}

void runSimulation(SimulationState& state) {
    printf("Running wave propagation simulation...\n");
    int n = state.numTriangles;
    for (size_t t = 0; t < state.numTimesteps; ++t) {
        int source = t < state.numTimesteps/2 ? int(state.sourceIndex) : -1;
        propagate<<<(n+63)/64,64>>>(state.history.data+(t+maxDelay)*n, state.weights.data,
                                     state.delays.data, n, source, state.reflectivity);
        check(cudaGetLastError());
        if ((t+1)%10 == 0 || t+1 == state.numTimesteps)
            printf("  Timestep %zu/%zu\n", t+1, state.numTimesteps);
    }
    check(cudaDeviceSynchronize());
}

// Each warp covers adjacent triangles, with different warps testing different
// lags. Resolve ties by the earliest lag, including all-zero signals.
__global__ void correlate(const float* history, float* distances, int n, int steps, int source) {
    __shared__ float scores[8][32];
    __shared__ int lags[8][32];
    int x = threadIdx.x, y = threadIdx.y;
    int i = blockIdx.x*32+x;
    float best = 0;
    int lag = 0;
    if (i < n) {
        for (int t = y; t < steps; t += 8) {
            float sum = 0;
            for (int k = 0; k < steps-t; ++k)
                sum += __fmul_rn(history[size_t(k)*n+source], history[size_t(k+t)*n+i]);
            if (sum > best) {
                best = sum;
                lag = t;
            }
        }
    }
    scores[y][x] = best;
    lags[y][x] = lag;
    __syncthreads();
    if (y == 0 && i < n) {
        for (int k = 1; k < 8; ++k) {
            float s = scores[k][x];
            if (s > best || (s == best && lags[k][x] < lag)) {
                best = s;
                lag = lags[k][x];
            }
        }
        distances[i] = WAVE_SPEED * lag;
    }
}

void computeDistances(SimulationState& state) {
    printf("Computing distances via cross-correlation...\n");
    int n = state.numTriangles;
    correlate<<<(n+31)/32,dim3(32,8)>>>(state.history.data + maxDelay*n, state.result.data,
                                         n, state.numTimesteps, state.sourceIndex);
    check(cudaGetLastError());
    check(cudaMemcpy(state.distances.data(), state.result.data, n*sizeof(float), cudaMemcpyDeviceToHost));
}

// ============================================================================
// Validation
// ============================================================================

bool validateResults(SimulationState& state) {
    state.radB.resize(state.numTriangles * state.numTimesteps);
    if (!state.radB.empty())
        check(cudaMemcpy(state.radB.data(), state.history.data+maxDelay*state.numTriangles,
                         state.radB.size()*sizeof(float), cudaMemcpyDeviceToHost));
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
    int receivedEnergy = 0;
    for (size_t i = 0; i < state.numTriangles; ++i) {
        for (size_t t = 0; t < state.numTimesteps; ++t) {
            if (state.radB[state.idxTN(t, i)] > EPSILON) {
                receivedEnergy++;
                break;
            }
        }
    }

    printf("  Triangles receiving energy: %d/%zu\n", receivedEnergy, state.numTriangles);

    if (receivedEnergy == 0) {
        printf("  ERROR: No triangles received energy - simulation failed\n");
        return false;
    }

    // Check Kij matrix (should have some non-zero entries)
    unsigned long long nonZeroKij;
    check(cudaMemcpy(&nonZeroKij, state.nonZero.data, sizeof(nonZeroKij), cudaMemcpyDeviceToHost));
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

    computeTimeDelays(state);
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
    size_t memRad = (maxDelay + t) * n * sizeof(val_t);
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

