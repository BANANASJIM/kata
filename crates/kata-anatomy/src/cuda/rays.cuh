#pragma once
#include "spatial.cuh"
#include <thrust/scan.h>
#include <thrust/sort.h>

namespace rays {
__device__ double component(V p, int i) { return i == 0 ? p.x : (i == 1 ? p.y : p.z); }

using spatial::Bounds;
using spatial::Tree;

__device__ bool intersects(Bounds b, V origin, V direction, double &start, double end) {
    start = 0.;
    for (int i = 0; i < 3; ++i) {
        double a = b.lower[i] - component(origin, i);
        double c = b.upper[i] - component(origin, i);
        double d = component(direction, i);
        if (d == 0.) {
            if (a > 0. || c < 0.)
                return false;
        } else {
            start = fmax(start, (d > 0. ? a : c) / d);
            end = fmin(end, (d > 0. ? c : a) / d);
        }
    }
    return start <= end;
}

struct Hit {
    Index face;
    double distance;
    V barycentric, normal;
};

struct Ray {
    V origin, direction;
    int z;
    V slope;

    __device__ Ray(V o, V d) : origin(o), direction(d) {
        z = fabs(d.x) > fabs(d.y) ? 0 : 1;
        if (fabs(d.z) > fabs(component(d, z)))
            z = 2;
        slope = d * (1. / component(d, z));
    }

    // Project along the ray onto its two minor axes (Woop, Benthin and Wald).
    __device__ V project(V point) const {
        V p = point - origin;
        double h = component(p, z);
        V q = p - slope * h;
        return {component(q, (z + 1) % 3), component(q, (z + 2) % 3), h};
    }

    __device__ static double edge(V a, V b) {
        // Prevent fused operations from giving different signs on a shared edge.
        return __dmul_rn(a.x, b.y) - __dmul_rn(a.y, b.x);
    }

    __device__ void test(Index face, const Index *tri, const V *points, Hit &hit) const {
        V u = points[tri[0]], v = points[tri[1]], w = points[tri[2]];
        V a = project(u), b = project(v), c = project(w);
        V t = {edge(b, c), edge(c, a), edge(a, b)};
        if ((t.x < 0. || t.y < 0. || t.z < 0.) && (t.x > 0. || t.y > 0. || t.z > 0.))
            return;
        double sum = t.x + t.y + t.z;
        if (sum == 0.)
            return;
        double d = t.dot({a.z, b.z, c.z}) / (sum * component(direction, z));
        if (d < 0. || d > hit.distance || (d == hit.distance && face >= hit.face))
            return;
        V normal = (v - u).cross(w - u);
        if (normal.dot(direction) != 0.)
            hit = {face, d, t * (1. / sum), normal.unit()};
    }
};

struct Sample {
    Index ray;
    Hit hit;

    __host__ __device__ bool operator<(const Sample &b) const {
        if (ray != b.ray)
            return ray < b.ray;
        if (hit.distance != b.hit.distance)
            return hit.distance < b.hit.distance;
        return hit.face < b.hit.face;
    }
};

template <bool all>
__device__ Index trace(const Tree &tree, Ray ray, Index i, Hit &hit, Sample *out, Index ignore) {
    Index n = 0;
    tree.visit([&](Bounds box, double &start) {
        return intersects(box, ray.origin, ray.direction, start, hit.distance);
    }, [&](Index face) {
        if (face != ignore)
            ray.test(face, tree.mesh.triangles + 3 * face, tree.mesh.points, hit);
        if (all && hit.face != tree.count) {
            if (out)
                out[n] = {i, hit};
            ++n;
            hit = {tree.count, INFINITY, {}, {}};
        }
        return hit.distance;
    });
    return n;
}

__device__ Hit nearest(const Tree &tree, Ray ray, Index ignore = ~Index{0}) {
    Hit hit{tree.count, INFINITY, {}, {}};
    trace<false>(tree, ray, 0, hit, nullptr, ignore);
    return hit;
}

__device__ Index collect(const Tree &tree, Ray ray, Index i, Sample *out) {
    Hit hit{tree.count, INFINITY, {}, {}};
    return trace<true>(tree, ray, i, hit, out, tree.count);
}

template <class T> void write_hits(const Buffer<T> &hits) {
    thrust::host_vector<T> result = hits;
    fwrite(result.data(), sizeof(T), result.size(), stdout);
}

void layers(Tree tree, const V *o, const V *d, Index size) {
    // Count before writing so that depth complexity has no per-ray cap.
    Buffer<Index> offsets(size + 1);
    auto start = ptr(offsets);
    each(size, [=] __device__(Index i) { start[i + 1] = collect(tree, {o[i], d[i]}, i, nullptr); });
    thrust::inclusive_scan(offsets.begin(), offsets.end(), offsets.begin());
    Buffer<Sample> hits(offsets.back());
    auto out = ptr(hits);
    each(size, [=] __device__(Index i) {
        if (start[i] < start[i + 1])
            collect(tree, {o[i], d[i]}, i, out + start[i]);
    });
    thrust::sort(hits.begin(), hits.end());
    write_hits(hits);
}

void run(bool all) {
    Index n = read_one<Index>(), count = read_one<Index>(), size = read_one<Index>();
    Buffer<V> origins = read_array<V>(size), directions = read_array<V>(size);
    Buffer<V> points = read_array<V>(n);
    Buffer<Index> triangles = read_array<Index>(count * 3);
    if (!size || !count)
        return;
    spatial::SpatialIndex storage(points, triangles);
    auto index = storage.tree;
    auto o = ptr(origins), d = ptr(directions);
    if (all)
        return layers(index, o, d, size);
    Buffer<Hit> hits(size);
    auto out = ptr(hits);
    each(size, [=] __device__(Index i) { out[i] = nearest(index, {o[i], d[i]}); });
    write_hits(hits);
}
} // namespace rays
