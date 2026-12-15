#pragma once
#include "config.cuh"
#include "vectors.cuh"
#define CUBQL_GPU_BUILDER_IMPLEMENTATION 1
#include <cuBQL/bvh.h>
#include <cuBQL/traversal/shrinkingRayQuery_device.h>
#include <climits>
#include <thrust/tabulate.h>

namespace spatial {
using BVH = cuBQL::bvh3d;
using Bounds = BVH::box_t;

__device__ V xyz(BVH::vec_t p) { return {p.x, p.y, p.z}; }

struct Mesh {
    const V *points;
    const Index *triangles;

    __device__ Bounds operator()(Index face) const {
        const Index *f = triangles + 3 * face;
        Bounds box;
        for (int j = 0; j < 3; ++j) {
            V p = points[f[j]];
            box = box.including(BVH::vec_t(p.x, p.y, p.z));
        }
        return box;
    }
};

struct Tree {
    Mesh mesh;
    BVH bvh;
    Index count;

    template <class Overlap, class Test>
    __device__ void visit(Overlap overlaps, Test test) const {
        // cuBQL prunes pending nodes at equality. Retain ties for the face index rule.
        auto examine = [&](uint32_t face) { return nextafter(test(face), double(INFINITY)); };
        auto intersect = [&](const BVH::Node &node, double &distance) { return overlaps(node.bounds, distance); };
        cuBQL::shrinkingRayQuery::device::forEachPrim(examine, bvh.nodes, bvh.primIDs, intersect, double(INFINITY));
    }
};

struct SpatialIndex {
    Tree tree;

    SpatialIndex(Buffer<V> &points, Buffer<Index> &triangles)
        : tree{{ptr(points), ptr(triangles)}, {}, triangles.size() / 3} {
        // Radix construction uses signed int for 2*n nodes and split midpoints.
        if (tree.count > INT_MAX / 2)
            throw std::runtime_error("Too many triangles for cuBQL radix construction");
        Buffer<Bounds> boxes(tree.count);
        thrust::tabulate(boxes.begin(), boxes.end(), tree.mesh);
        // A 30-bit prefix plus bisections of equal keys fits the traversal stack.
        cuBQL::BuildConfig config(cuda_config::triangles_per_leaf);
        cuBQL::cuda::radixBuilder<uint32_t>(tree.bvh, ptr(boxes), uint32_t(tree.count), config);
    }
    SpatialIndex(const SpatialIndex &) = delete;
    SpatialIndex &operator=(const SpatialIndex &) = delete;
    ~SpatialIndex() { cuBQL::cuda::free(tree.bvh); }
};
} // namespace spatial
