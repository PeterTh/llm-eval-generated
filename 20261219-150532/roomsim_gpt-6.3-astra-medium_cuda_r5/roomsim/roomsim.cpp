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
#include <cub/block/block_scan.cuh>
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
constexpr int HISTORY = 41;             // Longer than the diameter / wave speed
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
// CUDA storage and stackless visibility traversal
// ============================================================================

void checkCuda(cudaError_t result) {
    if (result != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(result));
        std::exit(EXIT_FAILURE);
    }
}

template<class T>
struct DeviceBuffer {
    T* data = nullptr;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    explicit DeviceBuffer(size_t count = 0) { if (count) allocate(count); }
    ~DeviceBuffer() { if (data) cudaFree(data); }

    void allocate(size_t count) { checkCuda(cudaMalloc(&data, count * sizeof(T))); }
    void upload(const std::vector<T>& src) {
        allocate(src.size());
        checkCuda(cudaMemcpy(data, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
};

// Depth-first layout. A missed box skips its entire subtree in one step.
struct Node {
    Vec3 center;
    unsigned next;
    Vec3 half;
    unsigned first;
};

void flatten(const Octree& tree, std::vector<Node>& nodes, std::vector<unsigned>& indices) {
    size_t index = nodes.size();
    nodes.push_back({tree.center, 0, tree.halfExtent, unsigned(indices.size())});
    indices.insert(indices.end(), tree.triangleIndices.begin(), tree.triangleIndices.end());
    for (const auto& child : tree.children)
        if (child) flatten(*child, nodes, indices);
    nodes[index].next = nodes.size();
}

__device__ bool intersectsBox(const Node& box, Vec3 mid, Vec3 d, Vec3 ad) {
    Vec3 c = mid - box.center;
    Vec3 h = box.half;
    Vec3 cross = d.cross(c);
    return fabsf(c.x) <= h.x + ad.x && fabsf(c.y) <= h.y + ad.y &&
           fabsf(c.z) <= h.z + ad.z &&
           fabsf(cross.x) <= h.y * ad.z + h.z * ad.y + EPSILON &&
           fabsf(cross.y) <= h.z * ad.x + h.x * ad.z + EPSILON &&
           fabsf(cross.z) <= h.x * ad.y + h.y * ad.x + EPSILON;
}

__device__ bool blocked(const Triangle* triangles, const Node* nodes, const unsigned* indices,
                        unsigned i, unsigned j, Vec3 from, Vec3 v, float length) {
    Vec3 dir = v / length;
    Vec3 d = v * 0.5f;
    Vec3 mid = from + d;
    Vec3 ad(fabsf(d.x), fabsf(d.y), fabsf(d.z));
    for (unsigned k = 0; k < nodes[0].next;) {
        Node node = nodes[k];
        if (k && !intersectsBox(node, mid, d, ad)) {
            k = node.next;
            continue;
        }
        // Only leaves have entries between consecutive first offsets.
        for (unsigned p = node.first; p < nodes[k + 1].first; ++p) {
            unsigned id = indices[p];
            if (id == i || id == j) continue;
            const Triangle& tri = triangles[id];
            Vec3 e1 = tri.b - tri.a, e2 = tri.c - tri.a;
            Vec3 pv = dir.cross(e2);
            float det = e1.dot(pv);
            if (fabsf(det) < EPSILON) continue;
            float inv = 1.0f / det;
            Vec3 tv = from - tri.a;
            float u = tv.dot(pv) * inv;
            if (u < 0 || u > 1) continue;
            Vec3 qv = tv.cross(e1);
            float w = dir.dot(qv) * inv;
            if (w < 0 || u + w > 1) continue;
            float dist = e2.dot(qv) * inv;
            if (dist > EPSILON && dist < length - EPSILON) return true;
        }
        ++k;
    }
    return false;
}

// ============================================================================
// Reproduce the original mt19937 stream, including its row-major consumption.
// ============================================================================

constexpr int MT_SIZE = 624;
constexpr int MT_ROUNDS = 32;
constexpr int CHUNK = MT_SIZE * MT_ROUNDS;
constexpr int BATCH = 1 << 18;  // Pairs per batch, bounding random sample storage

__host__ __device__ inline unsigned twist(unsigned a, unsigned b, unsigned c) {
    unsigned bits = (a & 0x80000000u) | (b & 0x7fffffffu);
    return c ^ (bits >> 1) ^ ((0u - (bits & 1u)) & 0x9908b0dfu);
}

// Advance the recurrence in vectorizable spans on the host. Only one state
// per chunk crosses PCIe. GPU blocks independently expand and temper chunks.
struct RandomStream {
    unsigned words[MT_SIZE];
    int offset = 0;

    RandomStream() {
        words[0] = 42;
        for (unsigned i = 1; i < MT_SIZE; ++i)
            words[i] = 1812433253u * (words[i-1] ^ (words[i-1] >> 30)) + i;
        advance();
    }

    void advance() {
        for (int i = 0; i < 227; ++i)
            words[i] = twist(words[i], words[i+1], words[i+397]);
        for (int i = 227; i < 623; ++i)
            words[i] = twist(words[i], words[i+1], words[i-227]);
        words[623] = twist(words[623], words[0], words[396]);
    }

    void checkpoints(unsigned* seeds, int count) {
        int end = offset + count;
        for (int pos = 0; pos < end; pos += MT_SIZE) {
            if (pos % CHUNK == 0) memcpy(seeds + pos / MT_ROUNDS, words, sizeof(words));
            if (pos + MT_SIZE <= end) advance();
        }
        offset = end % MT_SIZE;
    }
};

__device__ float uniformSample(unsigned x) {
    x ^= x >> 11;
    x ^= (x << 7) & 0x9d2c5680u;
    x ^= (x << 15) & 0xefc60000u;
    x ^= x >> 18;
    return fminf(float(x) * 0x1p-32f, 0x1.fffffep-1f);
}

__global__ void expandSamples(const unsigned* seeds, float* samples) {
    __shared__ unsigned state[MT_SIZE];
    int lane = threadIdx.x;
    for (int i = lane; i < MT_SIZE; i += 208) {
        unsigned x = seeds[blockIdx.x * MT_SIZE + i];
        state[i] = x;
        samples[blockIdx.x * CHUNK + i] = uniformSample(x);
    }
    __syncthreads();
    for (int r = 1; r < MT_ROUNDS; ++r) {
        // Each span is shorter than the recurrence lag of 227 words.
        #pragma unroll
        for (int i = lane; i < MT_SIZE; i += 208) {
            unsigned x = twist(state[i], state[(i+1)%MT_SIZE], state[(i+397)%MT_SIZE]);
            __syncthreads();
            state[i] = x;
            samples[blockIdx.x * CHUNK + r * MT_SIZE + i] = uniformSample(x);
            __syncthreads();
        }
    }
}

// One bit per pair. Prefix sums give each surviving pair its exact sample
// offset without serializing the ray threads or drawing for culled pairs.
__global__ void classify(const Triangle* triangles, unsigned n, size_t total,
                         unsigned* masks, unsigned char* delays, int* minDelay) {
    size_t p = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    bool active = false;
    int delay = HISTORY;
    if (p < total) {
        unsigned i = p / n, j = p % n;
        const Triangle& a = triangles[i];
        const Triangle& b = triangles[j];
        active = i != j && a.normal().dot(b.normal()) <= 0.99f;
        // The radius is 10, so all delays fit in [0, 40].
        // Inactive pairs have zero weight. Point them into older history
        // so that no thread reads from a timestep still being written.
        if (active) delay = int(ceilf((a.center()-b.center()).norm() * INV_WAVE_SPEED));
        delays[size_t(j)*n+i] = delay;
    }
    unsigned mask = __ballot_sync(0xffffffff, active);
    for (int d = 16; d; d /= 2)
        delay = min(delay, __shfl_down_sync(0xffffffff, delay, d));
    if (p < total && !(threadIdx.x & 31)) {
        masks[p/32] = mask;
        atomicMin(minDelay, delay);
    }
}

__global__ void rankMasks(const unsigned* masks, unsigned* ranks, size_t words, unsigned* counts) {
    using Scan = cub::BlockScan<unsigned, 256>;
    __shared__ typename Scan::TempStorage storage;
    unsigned base = 0;
    for (int k = 0; k < BATCH/32; k += 256) {
        size_t p = size_t(blockIdx.x) * (BATCH/32) + k + threadIdx.x;
        unsigned rank, sum;
        Scan(storage).ExclusiveSum(p < words ? __popc(masks[p]) : 0, rank, sum);
        if (p < words) ranks[p] = base + rank;
        base += sum;
        __syncthreads();
    }
    if (!threadIdx.x) counts[blockIdx.x] = base;
}

__device__ Vec3 point(const Triangle& t, float u, float v) {
    if (u + v > 1) {
        u = 1 - u;
        v = 1 - v;
    }
    return t.a + (t.b - t.a) * u + (t.c - t.a) * v;
}

__global__ void formFactors(const Triangle* triangles, const float* areas, const Node* nodes,
                            const unsigned* indices, const unsigned* masks, const unsigned* ranks,
                            const float4* samples, size_t start, size_t total, unsigned n,
                            float* weights, unsigned long long* nonzero) {
    constexpr int threads = 128;
    __shared__ float contributions[threads];
    int lane = threadIdx.x;
    size_t p = start + (blockIdx.x * threads + lane) / NUM_RAYS;
    int ray = lane % NUM_RAYS;
    float value = 0;
    unsigned i = p / n, j = p % n;
    if (p < total) {
        unsigned mask = masks[p/32], bit = 1u << (p%32);
        if (mask & bit) {
            unsigned rank = ranks[p/32] + __popc(mask & (bit-1));
            float4 uv = samples[rank*NUM_RAYS + ray];
            const Triangle& a = triangles[i];
            const Triangle& b = triangles[j];
            Vec3 from = point(a, uv.x, uv.y);
            Vec3 v = point(b, uv.z, uv.w) - from;
            float sq = v.squaredNorm(), length = sqrtf(sq);
            float ci = v.dot(a.normal()) / length, cj = (-v).dot(b.normal()) / length;
            if (sq >= EPSILON && ci > 0 && cj > 0 &&
                !blocked(triangles, nodes, indices, i, j, from, v, length))
                value = (ci * cj) / (PI * sq);
        }
    }
    contributions[lane] = value;
    __syncwarp();
    bool valid = false;
    if (!ray && p < total) {
        float sum = 0;
        #pragma unroll
        for (int r = 0; r < NUM_RAYS; ++r) sum += contributions[lane+r];
        float kij = sum * INV_NUM_RAYS;
        valid = kij > EPSILON;
        weights[size_t(j)*n+i] = fminf(kij * areas[j], ONE);
    }
    int count = __syncthreads_count(valid);
    if (!lane && count) atomicAdd(nonzero, (unsigned long long)count);
}

struct SimulationState {
    size_t numTriangles, numTimesteps, sourceIndex;
    float reflectivity;
    int minDelay = HISTORY;
    std::vector<float> distances;
    DeviceBuffer<Triangle> triangles;
    DeviceBuffer<Node> nodes;
    DeviceBuffer<unsigned> indices;
    DeviceBuffer<float> areas, weights, radiosity;
    DeviceBuffer<unsigned char> delays;
    unsigned long long nonZeroKij;
    int receivedEnergy;
};


void initializeSimulation(SimulationState& state, int subdivisions, size_t timesteps,
                          size_t sourceIdx, val_t reflectivity) {
    IcosphereMesh mesh(subdivisions, 10.0f);
    size_t n = state.numTriangles = mesh.triangles.size();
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
    nodes.push_back({{}, 0, {}, unsigned(indices.size())});
    state.nodes.upload(nodes);
    state.indices.upload(indices);
    state.triangles.upload(mesh.triangles);
    std::vector<float> areas;
    for (const Triangle& tri : mesh.triangles) areas.push_back(tri.area());
    state.areas.upload(areas);
    state.distances.resize(n);
    state.weights.allocate(n*n);
    state.delays.allocate(n*n);
    state.radiosity.allocate((timesteps + HISTORY) * n);
    checkCuda(cudaMemset(state.radiosity.data, 0, HISTORY * n * sizeof(float)));
}

void computeFormFactors(SimulationState& state) {
    size_t n = state.numTriangles, total = n*n;
    size_t words = (total+31)/32, batches = (total+BATCH-1)/BATCH;
    DeviceBuffer<unsigned> masks(words), ranks(words), counts(batches);
    printf("Computing time delays (Tau)...\n");
    DeviceBuffer<int> minDelay(1);
    checkCuda(cudaMemcpy(minDelay.data, &state.minDelay, sizeof(int), cudaMemcpyHostToDevice));
    classify<<<(total+255)/256, 256>>>(state.triangles.data, n, total, masks.data, state.delays.data, minDelay.data);
    checkCuda(cudaGetLastError());
    printf("Computing form factors (Kij)...\n");
    rankMasks<<<batches, 256>>>(masks.data, ranks.data, words, counts.data);
    checkCuda(cudaGetLastError());
    std::vector<unsigned> active(batches);
    checkCuda(cudaMemcpy(active.data(), counts.data, batches*sizeof(unsigned), cudaMemcpyDeviceToHost));

    checkCuda(cudaMemcpy(&state.minDelay, minDelay.data, sizeof(int), cudaMemcpyDeviceToHost));
    RandomStream stream;
    size_t chunks = (std::min(total, size_t(BATCH))*NUM_RAYS*4 + MT_SIZE + CHUNK-1)/CHUNK;
    std::vector<unsigned> seeds(chunks * MT_SIZE);
    DeviceBuffer<unsigned> checkpoints(seeds.size());
    DeviceBuffer<float> samples(chunks * CHUNK);
    DeviceBuffer<unsigned long long> nonzero(1);
    checkCuda(cudaMemset(nonzero.data, 0, sizeof(unsigned long long)));
    for (size_t batch = 0; batch < batches; ++batch) {
        size_t start = batch * BATCH;
        int offset = stream.offset, draws = active[batch] * NUM_RAYS * 4;
        int blocks = (offset + draws + CHUNK-1)/CHUNK;
        if (draws) {
            stream.checkpoints(seeds.data(), draws);
            checkCuda(cudaMemcpy(checkpoints.data, seeds.data(), blocks*MT_SIZE*sizeof(unsigned),
                                 cudaMemcpyHostToDevice));
            expandSamples<<<blocks, 208>>>(checkpoints.data, samples.data);
            checkCuda(cudaGetLastError());
        }
        size_t pairs = std::min(total-start, size_t(BATCH));
        formFactors<<<(pairs*NUM_RAYS+127)/128, 128>>>(
            state.triangles.data, state.areas.data, state.nodes.data, state.indices.data,
            masks.data, ranks.data, reinterpret_cast<float4*>(samples.data+offset),
            start, total, n, state.weights.data, nonzero.data);
        checkCuda(cudaGetLastError());
    }
    checkCuda(cudaMemcpy(&state.nonZeroKij, nonzero.data, sizeof(state.nonZeroKij), cudaMemcpyDeviceToHost));
    printf("  Progress: %zu/%zu triangles\n", n, n);
}

// Each lane owns a receiver. Transposed matrices coalesce the warp's reads
// while preserving the original emitter summation order. Zero history handles
// waves that have not yet arrived, without a branch in the inner loop.
__global__ void propagate(const float* __restrict__ weights, const unsigned char* __restrict__ delays,
                          float* current, unsigned n, float rho, unsigned source, size_t t, size_t timeOff) {
    current += blockIdx.y * n;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float sum = 0;
    #pragma unroll 8
    for (unsigned j = 0; j < n; ++j) {
        size_t p = size_t(j)*n+i;
        int delay = delays[p];
        float rad = current[int(j) - delay*int(n)];
        if (rad > 0 && weights[p] > 0) sum += weights[p] * rad;
    }
    current[i] = rho * sum + float(i == source && t + blockIdx.y < timeOff);
}

void runSimulation(SimulationState& state) {
    printf("Running wave propagation simulation...\n");
    size_t n = state.numTriangles;
    // No wave can arrive within a group of minDelay consecutive steps.
    // The stream orders groups, while grid.y processes each group in parallel.
    for (size_t t = 0; t < state.numTimesteps; t += state.minDelay) {
        size_t steps = std::min(size_t(state.minDelay), state.numTimesteps-t);
        dim3 grid((n+31)/32, steps);
        propagate<<<grid, 32>>>(state.weights.data, state.delays.data,
            state.radiosity.data + (HISTORY+t)*n, n, state.reflectivity,
            state.sourceIndex, t, state.numTimesteps/2);
        checkCuda(cudaGetLastError());
        for (size_t k = t+1; k <= t+steps; ++k)
            if (k%10 == 0 || k == state.numTimesteps)
                printf("  Timestep %zu/%zu\n", k, state.numTimesteps);
    }
    checkCuda(cudaDeviceSynchronize());
}

// Each warp searches disjoint lags for one receiver. Resolve ties in favor
// of the earliest lag, as in the original strict greater-than comparison.
__global__ void correlate(const float* rad, size_t n, size_t steps, unsigned source, float* distances, int* received) {
    unsigned lane = threadIdx.x % 32, i = blockIdx.x * 4 + threadIdx.x / 32;
    if (i >= n) return;
    float best = 0;
    int lag = 0;
    for (size_t t = lane; t < steps; t += 32) {
        float sum = 0;
        for (size_t k = 0; k < steps-t; ++k)
            sum += rad[k*n+source] * rad[(k+t)*n+i];
        if (sum > best) {
            best = sum;
            lag = t;
        }
    }
    for (int d = 16; d; d /= 2) {
        float other = __shfl_down_sync(0xffffffff, best, d);
        int index = __shfl_down_sync(0xffffffff, lag, d);
        if (other > best || (other == best && index < lag)) {
            best = other;
            lag = index;
        }
    }
    bool energy = false;
    for (size_t k = lane; k < steps; k += 32)
        energy |= rad[k*n+i] > EPSILON;
    bool anyEnergy = __any_sync(0xffffffff, energy);
    if (!lane) {
        distances[i] = WAVE_SPEED * lag;
        if (anyEnergy) atomicAdd(received, 1);
    }
}

void computeDistances(SimulationState& state) {
    printf("Computing distances via cross-correlation...\n");
    size_t n = state.numTriangles;
    DeviceBuffer<float> distances(n);
    DeviceBuffer<int> received(1);
    checkCuda(cudaMemset(received.data, 0, sizeof(int)));
    correlate<<<(n+3)/4, 128>>>(state.radiosity.data + HISTORY*n, n, state.numTimesteps,
                                 state.sourceIndex, distances.data, received.data);
    checkCuda(cudaGetLastError());
    checkCuda(cudaMemcpy(&state.receivedEnergy, received.data, sizeof(int), cudaMemcpyDeviceToHost));
    checkCuda(cudaMemcpy(state.distances.data(), distances.data, n*sizeof(float), cudaMemcpyDeviceToHost));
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
    size_t memRad = (HISTORY + t) * n * sizeof(val_t);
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

