#pragma once
#include "vectors.cuh"
#include <thrust/scan.h>
#include <thrust/sort.h>

namespace rays {
__device__ double component(V p, int i) { return i == 0 ? p.x : (i == 1 ? p.y : p.z); }

struct Bounds {
    V low, high;

    __host__ __device__ Bounds join(Bounds b) const {
        return {{fmin(low.x, b.low.x), fmin(low.y, b.low.y), fmin(low.z, b.low.z)},
                {fmax(high.x, b.high.x), fmax(high.y, b.high.y), fmax(high.z, b.high.z)}};
    }

    __device__ bool intersects(V origin, V direction, double end) const {
        if (low.x > high.x)
            return false;
        double start = 0.;
        for (int i = 0; i < 3; ++i) {
            double a = component(low, i) - component(origin, i);
            double b = component(high, i) - component(origin, i);
            double d = component(direction, i);
            if (d == 0.) {
                if (a > 0. || b < 0.)
                    return false;
            } else {
                start = fmax(start, (d > 0. ? a : b) / d);
                end = fmin(end, (d > 0. ? b : a) / d);
            }
        }
        return start <= end;
    }

    __device__ unsigned morton(V p) const {
        constexpr int bits = sizeof(unsigned) * 8 / 3;
        constexpr unsigned top = (1u << bits) - 1;
        unsigned key = 0;
        for (int i = 0; i < 3; ++i) {
            double range = component(high - low, i);
            if (range == 0.)
                continue;
            unsigned u = unsigned(top * component(p - low, i) / range);
            for (int j = 0; j < bits; ++j)
                key |= ((u >> j) & 1u) << (3 * j + i);
        }
        return key;
    }
};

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

struct Mesh {
    const V *points;
    const Index *triangles;

    __device__ Bounds box(Index face) const {
        const Index *f = triangles + 3 * face;
        V a = points[f[0]], b = points[f[1]], c = points[f[2]];
        return Bounds{a, a}.join({b, b}).join({c, c});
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

struct Tree {
    Mesh mesh;
    const Index *ids;
    const Bounds *boxes;
    Index base, count;

    template <bool all>
    __device__ Index trace(Ray ray, Index i, Hit &hit, Sample *out, Index ignore) const {
        Index n = 0, node = 1;
        while (node) {
            if (boxes[node].intersects(ray.origin, ray.direction, hit.distance)) {
                if (node < base) {
                    node *= 2;
                    continue;
                }
                Index face = ids[node - base];
                if (face != ignore)
                    ray.test(face, mesh.triangles + 3 * face, mesh.points, hit);
                if (all && hit.face != count) {
                    if (out)
                        out[n] = {i, hit};
                    ++n;
                    hit = {count, INFINITY, {}, {}};
                }
            }
            while (node & 1)
                node /= 2;
            if (node)
                ++node;
        }
        return n;
    }

    __device__ Hit nearest(Ray ray, Index ignore = ~Index{0}) const {
        Hit hit{count, INFINITY, {}, {}};
        trace<false>(ray, 0, hit, nullptr, ignore);
        return hit;
    }

    __device__ Index collect(Ray ray, Index i, Sample *out) const {
        Hit hit{count, INFINITY, {}, {}};
        return trace<true>(ray, i, hit, out, count);
    }
};

template <class T> void write_hits(const Buffer<T> &hits) {
    thrust::host_vector<T> result = hits;
    fwrite(result.data(), sizeof(T), result.size(), stdout);
}

void layers(Tree tree, const V *o, const V *d, Index size) {
    // Count before writing so that depth complexity has no per-ray cap.
    Buffer<Index> offsets(size + 1);
    auto start = ptr(offsets);
    each(size, [=] __device__(Index i) { start[i + 1] = tree.collect({o[i], d[i]}, i, nullptr); });
    thrust::inclusive_scan(offsets.begin(), offsets.end(), offsets.begin());
    Buffer<Sample> hits(offsets.back());
    auto out = ptr(hits);
    each(size, [=] __device__(Index i) {
        if (start[i] < start[i + 1])
            tree.collect({o[i], d[i]}, i, out + start[i]);
    });
    thrust::sort(hits.begin(), hits.end());
    write_hits(hits);
}

Tree build(Buffer<V> &points, Buffer<Index> &triangles, Buffer<Index> &faces, Buffer<Bounds> &boxes) {
    Index count = triangles.size() / 3;
    Mesh mesh{ptr(points), ptr(triangles)};
    Buffer<unsigned> codes(count);
    faces.resize(count);
    auto key = ptr(codes);
    auto ids = ptr(faces);
    auto range = thrust::transform_reduce(points.begin(), points.end(),
        [] __host__ __device__(V p) { return Bounds{p, p}; }, Bounds{points[0], points[0]},
        [] __host__ __device__(Bounds a, Bounds b) { return a.join(b); });
    each(count, [=] __device__(Index i) {
        Bounds b = mesh.box(i);
        key[i] = range.morton((b.low + b.high) * .5);
        ids[i] = i;
    });
    thrust::sort_by_key(codes.begin(), codes.end(), faces.begin());
    // Empty leaves keep the tree complete for a stackless traversal.
    Index base = 1;
    while (base < count)
        base *= 2;
    boxes.resize(2 * base);
    auto tree = ptr(boxes);
    each(base, [=] __device__(Index i) {
        V empty{INFINITY, INFINITY, INFINITY};
        tree[base + i] = i < count ? mesh.box(ids[i]) : Bounds{empty, empty * -1.};
    });
    for (Index level = base / 2; level; level /= 2)
        each(level, [=] __device__(Index i) {
            Index j = level + i;
            tree[j] = tree[2 * j].join(tree[2 * j + 1]);
        });
    return {mesh, ids, tree, base, count};
}

void run(bool all) {
    Index n = read_one<Index>(), count = read_one<Index>(), size = read_one<Index>();
    Buffer<V> origins = read_array<V>(size), directions = read_array<V>(size);
    Buffer<V> points = read_array<V>(n);
    Buffer<Index> triangles = read_array<Index>(count * 3);
    if (!size || !count)
        return;
    Buffer<Index> leaves;
    Buffer<Bounds> boxes;
    auto index = build(points, triangles, leaves, boxes);
    auto o = ptr(origins), d = ptr(directions);
    if (all)
        return layers(index, o, d, size);
    Buffer<Hit> hits(size);
    auto out = ptr(hits);
    each(size, [=] __device__(Index i) { out[i] = index.nearest({o[i], d[i]}); });
    write_hits(hits);
}
} // namespace rays
