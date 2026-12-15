#pragma once
#include "rays.cuh"

namespace nearest {
using rays::Bounds;
using rays::Hit;
using rays::Tree;

__device__ double bound(Bounds b, V p) {
    V a = b.low - p, c = p - b.high;
    V delta{fmax(0., fmax(a.x, c.x)), fmax(0., fmax(a.y, c.y)), fmax(0., fmax(a.z, c.z))};
    return delta.square();
}

struct Candidate {
    Hit hit;
    V delta;

    __device__ void take(Index face, V normal, V weights, V offset) {
        double d = offset.square();
        if (d < hit.distance || (d == hit.distance && face < hit.face)) {
            hit = {face, d, weights, normal};
            delta = offset;
        }
    }

    __device__ void edge(Index face, V normal, V a, V b, V u, V v) {
        V e = b - a;
        double t = fmin(1., fmax(0., -a.dot(e) / e.square()));
        take(face, normal, u * (1. - t) + v * t, a * (1. - t) + b * t);
    }

    __device__ void test(Index face, V a, V b, V c, V p, V axis, double min_cos) {
        V u = b - a, v = c - a, n = u.cross(v);
        if (n.square() == 0. || (min_cos > -1. && n.dot(axis) < min_cos * sqrt(n.square())))
            return;
        double y_weight = (p - a).cross(v).dot(n), z_weight = u.cross(p - a).dot(n);
        V w{n.square() - y_weight - z_weight, y_weight, z_weight};
        if (w.x >= 0. && w.y >= 0. && w.z >= 0.) {
            take(face, n, w * (1. / (n.square())), n * ((a - p).dot(n) / n.square()));
            return;
        }
        V x{1., 0., 0.}, y{0., 1., 0.}, z{0., 0., 1.};
        if (w.x < 0.)
            edge(face, n, b - p, c - p, y, z);
        if (w.y < 0.)
            edge(face, n, c - p, a - p, z, x);
        if (w.z < 0.)
            edge(face, n, a - p, b - p, x, y);
    }
};

__device__ Candidate search(Tree tree, V p, V axis, double min_cos) {
    Candidate best{{tree.count, INFINITY, {}, {}}, {}};
    Index node = 1, pending = 0;
    while (true) {
        if (node < tree.base) {
            double a = bound(tree.boxes[2 * node], p), b = bound(tree.boxes[2 * node + 1], p);
            if (isfinite(fmin(a, b)) && fmin(a, b) <= best.hit.distance) {
                // Visit the nearer box first. One bit per level records an outstanding sibling.
                pending = 2 * pending + (isfinite(fmax(a, b)) && fmax(a, b) <= best.hit.distance);
                node = 2 * node + (b < a);
                continue;
            }
        } else if (node - tree.base < tree.count) {
            Index face = tree.ids[node - tree.base];
            auto tri = tree.mesh.triangles + face * 3;
            auto v = tree.mesh.points;
            best.test(face, v[tri[0]], v[tri[1]], v[tri[2]], p, axis, min_cos);
        }
        if (!pending)
            break;
        int levels = __ffsll(pending) - 1;
        node = (node >> levels) ^ 1;
        pending = (pending >> levels) ^ 1;
    }
    if (best.hit.face != tree.count) {
        best.hit.normal = best.hit.normal.unit();
        best.hit.distance = sqrt(best.hit.distance);
        if (best.hit.distance > 0.)
            best.delta = best.delta * (1. / best.hit.distance);
    }
    return best;
}

void run() {
    Index n = read_one<Index>(), count = read_one<Index>(), size = read_one<Index>();
    bool filter = read_one<Index>();
    Buffer<V> queries = read_array<V>(size);
    double min_cos = filter ? read_one<double>() : -1.;
    Buffer<V> normals = read_array<V>(filter ? size : 0), points = read_array<V>(n);
    Buffer<Index> triangles = read_array<Index>(count * 3), leaves;
    if (!size || !count)
        return;
    Buffer<Bounds> boxes;
    auto tree = rays::build(points, triangles, leaves, boxes);
    Buffer<Candidate> hits(size);
    auto out = ptr(hits);
    auto q = ptr(queries), axes = ptr(normals);
    each(size, [=] __device__(Index i) {
        out[i] = search(tree, q[i], filter ? axes[i].unit() : V{}, min_cos);
    });
    rays::write_hits(hits);
}
} // namespace nearest
