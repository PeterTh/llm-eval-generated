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
    explicit constexpr Vec3(val_t v) : x(v), y(v), z(v) {}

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
// The depth-first layout lets each ray skip a missed subtree in one step.
// A leaf references a contiguous range in the triangle index array.
struct FlatNode {
    Vec3 center;
    unsigned next;
    Vec3 halfExtent;
    unsigned begin, end;

    __device__ bool intersects(Vec3 mid, Vec3 d, Vec3 ad) const {
        Vec3 c = mid - center;
        if (fabsf(c.x) > halfExtent.x + ad.x ||
            fabsf(c.y) > halfExtent.y + ad.y ||
            fabsf(c.z) > halfExtent.z + ad.z) return false;
        Vec3 v = d.cross(c);
        return fabsf(v.x) <= halfExtent.y * ad.z + halfExtent.z * ad.y + EPSILON &&
               fabsf(v.y) <= halfExtent.z * ad.x + halfExtent.x * ad.z + EPSILON &&
               fabsf(v.z) <= halfExtent.x * ad.y + halfExtent.y * ad.x + EPSILON;
    }
};

void flatten(const Octree& tree, std::vector<FlatNode>& nodes, std::vector<unsigned>& ids) {
    size_t index = nodes.size();
    unsigned begin = ids.size();
    ids.insert(ids.end(), tree.triangleIndices.begin(), tree.triangleIndices.end());
    nodes.push_back({tree.center, 0, tree.halfExtent, begin, unsigned(ids.size())});
    for (const auto& child : tree.children)
        if (child) flatten(*child, nodes, ids);
    nodes[index].next = nodes.size();
}

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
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
        if (count) check(cudaMalloc(&data, count * sizeof(T)));
    }
    void upload(const std::vector<T>& src) {
        allocate(src.size());
        check(cudaMemcpy(data, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
};

// Generate the untempered MT19937 stream in bulk. The next 227 words
// depend only on earlier words, so the host compiler can vectorize the twist.
// Tempering and conversion to uniform floats are done by the ray threads.
class RandomStream {
public:
    static constexpr int N = 624;
private:
    uint32_t state[N];
public:
    RandomStream() {
        state[0] = 42;
        for (unsigned i = 1; i < N; ++i)
            state[i] = 1812433253u * (state[i-1] ^ (state[i-1] >> 30)) + i;
    }
    void generate(uint32_t* words, size_t count) {
        std::memcpy(words, state, sizeof(state));
        for (size_t i = 0; i < count; ++i) {
            uint32_t x = (words[i] & 0x80000000u) | (words[i+1] & 0x7fffffffu);
            words[i+N] = words[i+397] ^ (x >> 1) ^ ((0u - (x & 1u)) & 0x9908b0dfu);
        }
        std::memcpy(state, words + count, sizeof(state));
    }
};

__device__ float uniformSample(uint32_t x) {
    x ^= x >> 11;
    x ^= (x << 7) & 0x9d2c5680u;
    x ^= (x << 15) & 0xefc60000u;
    x ^= x >> 18;
    return fminf(float(x) * 0x1p-32f, 0x1.fffffep-1f);
}

__device__ Vec3 randomPointInTriangle(const Triangle& t, unsigned a, unsigned b) {
    float u = uniformSample(a), v = uniformSample(b);
    if (u + v > ONE) {
        u = ONE - u;
        v = ONE - v;
    }
    return t.a + (t.b - t.a) * u + (t.c - t.a) * v;
}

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
    const FlatNode* nodes;
    const unsigned* ids;

    __device__ bool blocked(Vec3 from, Vec3 delta, float length, unsigned i, unsigned j) const {
        Vec3 dir = delta / length;
        Vec3 d = delta * 0.5f, mid = from + d;
        Vec3 ad(fabsf(d.x), fabsf(d.y), fabsf(d.z));
        unsigned stop = nodes[0].next;
        for (unsigned k = 0; k < stop;) {
            const FlatNode& node = nodes[k];
            if (k && !node.intersects(mid, d, ad)) {
                k = node.next;
                continue;
            }
            for (unsigned p = node.begin; p < node.end; ++p) {
                unsigned id = ids[p];
                if (id == i || id == j) continue;
                const Triangle& tri = triangles[id];
                float hit = rayTriangleIntersect(from, dir, tri.a, tri.b, tri.c);
                if (hit > EPSILON && hit < length - EPSILON) return true;
            }
            ++k;
        }
        return false;
    }
};

constexpr unsigned THREADS = 256;
constexpr unsigned BATCH = THREADS * 32;  // One warp mask per scan thread.
static_assert(32 % NUM_RAYS == 0, "Rays for a pair must fit within a warp");

// Keep one mask per warp. Prefix counts give each surviving directed pair
// its exact position in the serial random stream, including across batches.
__global__ void delaysAndMasks(const Triangle* tris, unsigned n, uint8_t* delays,
                               unsigned* masks) {
    size_t pair = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    bool active = false;
    if (pair < size_t(n) * n) {
        unsigned i = pair / n, j = pair % n;
        const Triangle& a = tris[i];
        const Triangle& b = tris[j];
        active = i != j && a._normal.dot(b._normal) <= 0.99f;
        // Diameter 20 and wave speed 0.5 imply a maximum delay of 40.
        delays[size_t(j) * n + i] = __float2uint_ru((a.center() - b.center()).norm() * INV_WAVE_SPEED);
    }
    unsigned mask = __ballot_sync(0xffffffff, active);
    if (threadIdx.x % 32 == 0) masks[pair / 32] = mask;
}

__global__ void rankPairs(const unsigned* masks, unsigned* offsets, unsigned* counts) {
    using Scan = cub::BlockScan<unsigned, THREADS>;
    __shared__ typename Scan::TempStorage storage;
    size_t index = size_t(blockIdx.x) * THREADS + threadIdx.x;
    unsigned rank, total;
    Scan(storage).ExclusiveSum(unsigned(__popc(masks[index])), rank, total);
    offsets[index] = rank;
    if (!threadIdx.x) counts[blockIdx.x] = total;
}

__global__ void formFactors(Scene scene, unsigned n, size_t start, const unsigned* masks,
                            const unsigned* offsets, const uint4* samples,
                            const float* areas, float* weights, unsigned long long* nonzero) {
    constexpr int PAIRS = THREADS / NUM_RAYS;
    __shared__ float contributions[THREADS];
    unsigned lane = threadIdx.x % NUM_RAYS;
    size_t pair = start + blockIdx.x * PAIRS + threadIdx.x / NUM_RAYS;
    if (pair >= size_t(n) * n) return;
    unsigned i = pair / n, j = pair % n;
    unsigned mask = masks[pair / 32], bit = 1u << (pair % 32);
    float value = ZERO;
    if (mask & bit) {
        unsigned rank = offsets[pair / 32] + __popc(mask & (bit - 1));
        uint4 random = samples[rank * NUM_RAYS + lane];
        const Triangle& a = scene.triangles[i];
        const Triangle& b = scene.triangles[j];
        Vec3 from = randomPointInTriangle(a, random.x, random.y);
        Vec3 delta = randomPointInTriangle(b, random.z, random.w) - from;
        float d2 = delta.squaredNorm(), length = sqrtf(d2);
        float ci = delta.dot(a._normal) / length;
        float cj = (-delta).dot(b._normal) / length;
        if (d2 >= EPSILON && ci > ZERO && cj > ZERO &&
            !scene.blocked(from, delta, length, i, j))
            value = (ci * cj) / (PI * d2);
    }
    contributions[threadIdx.x] = value;
    __syncwarp();
    if (lane == 0) {
        // Sum in sampling order before folding in the emitter area.
        float sum = ZERO;
        #pragma unroll
        for (int r = 0; r < NUM_RAYS; ++r) sum += contributions[threadIdx.x + r];
        float kij = sum * INV_NUM_RAYS;
        weights[size_t(j) * n + i] = fminf(kij * areas[j], ONE);
        if (nonzero && kij > EPSILON) atomicAdd(nonzero, 1ULL);
    }
}

struct SimulationState {
    size_t numTriangles, numTimesteps, sourceIndex;
    float reflectivity;
    DeviceBuffer<Triangle> triangles;
    DeviceBuffer<FlatNode> nodes;
    DeviceBuffer<unsigned> ids;
    DeviceBuffer<float> areas, weights, history, results;
    DeviceBuffer<uint8_t> delays;
    DeviceBuffer<unsigned long long> nonzero;
    DeviceBuffer<unsigned> received;
    std::vector<float> distances;
};

void initializeSimulation(SimulationState& state, int subdivisions, size_t timesteps,
                          size_t sourceIdx, val_t reflectivity, bool validate) {
    IcosphereMesh mesh(subdivisions, 10.0f);
    size_t n = state.numTriangles = mesh.triangles.size();
    state.numTimesteps = timesteps;
    state.sourceIndex = sourceIdx % n;
    state.reflectivity = reflectivity;
    printf("Generated icosphere mesh with %zu triangles\n", n);
    printf("Building octree...\n");
    Octree tree;
    tree.build(mesh.triangles);
    std::vector<FlatNode> nodes;
    std::vector<unsigned> ids;
    flatten(tree, nodes, ids);
    std::vector<float> areas(n);
    for (size_t i = 0; i < n; ++i) areas[i] = mesh.triangles[i].area();
    state.triangles.upload(mesh.triangles);
    state.nodes.upload(nodes);
    state.ids.upload(ids);
    state.areas.upload(areas);
    state.weights.allocate(n*n);
    state.delays.allocate(n*n);
    state.history.allocate(n*timesteps);
    state.results.allocate(n);
    state.distances.resize(n);
    if (validate) {
        state.received.allocate(1);
        check(cudaMemset(state.received.data, 0, sizeof(unsigned)));
        state.nonzero.allocate(1);
        check(cudaMemset(state.nonzero.data, 0, sizeof(unsigned long long)));
    }
}

void computeFormFactors(SimulationState& state) {
    size_t n = state.numTriangles, pairs = n*n;
    unsigned batches = (pairs + BATCH - 1) / BATCH;
    DeviceBuffer<unsigned> masks, offsets, totals;
    size_t words = size_t(batches) * (BATCH / 32);
    masks.allocate(words);
    offsets.allocate(words);
    totals.allocate(batches);
    printf("Computing time delays (Tau)...\n");
    delaysAndMasks<<<batches * (BATCH / THREADS), THREADS>>>(
        state.triangles.data, n, state.delays.data, masks.data);
    rankPairs<<<batches, THREADS>>>(masks.data, offsets.data, totals.data);
    check(cudaGetLastError());
    std::vector<unsigned> counts(batches);
    check(cudaMemcpy(counts.data(), totals.data, batches * sizeof(unsigned), cudaMemcpyDeviceToHost));

    printf("Computing form factors (Kij)...\n");
    Scene scene{state.triangles.data, state.nodes.data, state.ids.data};
    RandomStream rng;
    // Overlap host stream generation and DMA with visibility tests.
    struct Slot {
        cudaStream_t stream;
        uint32_t* host;
        DeviceBuffer<uint4> samples;
    };
    Slot slots[2];
    unsigned depth = std::min(batches, 2u);
    size_t capacity = std::min(size_t(BATCH), pairs) * NUM_RAYS;
    for (unsigned s = 0; s < depth; ++s) {
        check(cudaStreamCreate(&slots[s].stream));
        check(cudaMallocHost(&slots[s].host, capacity * sizeof(uint4) + RandomStream::N * sizeof(uint32_t)));
        slots[s].samples.allocate(capacity);
    }
    for (unsigned b = 0; b < batches; ++b) {
        Slot& slot = slots[b % depth];
        check(cudaStreamSynchronize(slot.stream));
        size_t count = counts[b] * NUM_RAYS;
        rng.generate(slot.host, count * 4);
        check(cudaMemcpyAsync(slot.samples.data, slot.host + RandomStream::N, count * sizeof(uint4),
                              cudaMemcpyHostToDevice, slot.stream));
        size_t start = size_t(b) * BATCH;
        unsigned rays = std::min(size_t(BATCH), pairs - start) * NUM_RAYS;
        formFactors<<<(rays + THREADS - 1) / THREADS, THREADS, 0, slot.stream>>>(
            scene, n, start, masks.data, offsets.data, slot.samples.data,
            state.areas.data, state.weights.data, state.nonzero.data);
        check(cudaGetLastError());
    }
    for (unsigned s = 0; s < depth; ++s) {
        check(cudaStreamSynchronize(slots[s].stream));
        check(cudaStreamDestroy(slots[s].stream));
        check(cudaFreeHost(slots[s].host));
    }
    printf("  Progress: %zu/%zu triangles\n", n, n);
}

// Adjacent receivers read contiguous weights and delays. Each receiver
// accumulates in emitter order, with kernel boundaries between timesteps.
__global__ void propagate(unsigned n, unsigned t, const float* __restrict__ weights,
                          const uint8_t* __restrict__ delays, float* history,
                          unsigned source, float rho, unsigned timeOff) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float sum = ZERO;
    #pragma unroll 8
    for (unsigned j = 0; j < n; ++j) {
        size_t index = size_t(j) * n + i;
        unsigned delay = delays[index];
        float w = weights[index];
        if (delay <= t && delay != 0 && w > ZERO) {
            float rad = history[size_t(t - delay) * n + j];
            if (rad > ZERO) sum += __fmul_rn(w, rad);
        }
    }
    history[size_t(t) * n + i] = rho * sum + float(i == source && t < timeOff);
}

void runSimulation(SimulationState& state) {
    printf("Running wave propagation simulation...\n");
    unsigned n = state.numTriangles;
    for (size_t t = 0; t < state.numTimesteps; ++t) {
        propagate<<<(n + 63) / 64, 64>>>(n, t, state.weights.data, state.delays.data,
            state.history.data, state.sourceIndex, state.reflectivity, state.numTimesteps / 2);
        if ((t + 1) % 10 == 0 || t + 1 == state.numTimesteps)
            printf("  Timestep %zu/%zu\n", t + 1, state.numTimesteps);
    }
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
}

// Each warp handles one receiver. Compare lag indices explicitly so ties
// always select the first maximum, including an all-zero signal.
__global__ void correlate(unsigned n, unsigned steps, unsigned source,
                          const float* history, float* distances, unsigned* received) {
    unsigned i = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (i >= n) return;
    if (received) {
        bool energized = false;
        for (unsigned t = threadIdx.x % 32; t < steps; t += 32)
            energized |= history[size_t(t) * n + i] > EPSILON;
        if (__any_sync(0xffffffff, energized) && threadIdx.x % 32 == 0)
            atomicAdd(received, 1u);
    }
    float best = ZERO;
    unsigned lag = 0;
    for (unsigned t = threadIdx.x % 32; t < steps; t += 32) {
        float sum = ZERO;
        for (unsigned tt = t; tt < steps; ++tt)
            sum += __fmul_rn(history[size_t(tt - t) * n + source], history[size_t(tt) * n + i]);
        if (sum > best) {
            best = sum;
            lag = t;
        }
    }
    for (int d = 16; d; d >>= 1) {
        float other = __shfl_down_sync(0xffffffff, best, d);
        unsigned index = __shfl_down_sync(0xffffffff, lag, d);
        if (other > best || (other == best && index < lag)) {
            best = other;
            lag = index;
        }
    }
    if (threadIdx.x % 32 == 0) distances[i] = WAVE_SPEED * lag;
}

void computeDistances(SimulationState& state) {
    printf("Computing distances via cross-correlation...\n");
    size_t n = state.numTriangles;
    correlate<<<(n + 3) / 4, 128>>>(n, state.numTimesteps, state.sourceIndex,
                                     state.history.data, state.results.data, state.received.data);
    check(cudaGetLastError());
    check(cudaMemcpy(state.distances.data(), state.results.data, n * sizeof(float), cudaMemcpyDeviceToHost));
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
    unsigned receivedEnergy;
    check(cudaMemcpy(&receivedEnergy, state.received.data, sizeof(receivedEnergy), cudaMemcpyDeviceToHost));
    printf("  Triangles receiving energy: %u/%zu\n", receivedEnergy, state.numTriangles);

    if (receivedEnergy == 0) {
        printf("  ERROR: No triangles received energy - simulation failed\n");
        return false;
    }

    // Check Kij matrix (should have some non-zero entries)
    unsigned long long nonZeroKij;
    check(cudaMemcpy(&nonZeroKij, state.nonzero.data, sizeof(nonZeroKij), cudaMemcpyDeviceToHost));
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
        std::memcpy(&bits, &state.distances[i], sizeof(bits));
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
                         static_cast<size_t>(sourceIdx), reflectivity, validate);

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
    size_t memTau = n * n * sizeof(uint8_t);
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

