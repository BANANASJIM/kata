#pragma once
#include "rays.cuh"

namespace visibility {
struct Site {
    Index face;
    V position, normal;
};

void run() {
    Index n = read_one<Index>(), count = read_one<Index>();
    Index size = read_one<Index>(), views = read_one<Index>();
    double cosine = read_one<double>(), offset = read_one<double>();
    Buffer<V> directions = read_array<V>(views);
    Buffer<Index> faces = read_array<Index>(size);
    Buffer<V> weights = read_array<V>(size);
    Buffer<V> points = read_array<V>(n);
    Buffer<Index> triangles = read_array<Index>(count * 3);
    if (!size || !views)
        return;
    Buffer<Index> leaves;
    Buffer<rays::Bounds> boxes;
    auto tree = rays::build(points, triangles, leaves, boxes);
    Buffer<Site> sites(size);
    auto s = ptr(sites);
    auto f = ptr(faces);
    auto w = ptr(weights);
    each(size, [=] __device__(Index i) {
        auto t = tree.mesh.triangles + f[i] * 3;
        auto p = tree.mesh.points;
        V a = p[t[0]], u = p[t[1]] - a, v = p[t[2]] - a;
        V b = w[i] * (1. / (w[i].x + w[i].y + w[i].z));
        s[i] = {f[i], a + u * b.y + v * b.z, u.cross(v)};
    });
    Buffer<uint32_t> codes(size * views);
    auto out = ptr(codes);
    auto d = ptr(directions);
    each(size * views, [=] __device__(Index i) {
        Site site = s[i % size];
        V eye = d[i / size];
        double dot = site.normal.dot(eye);
        if (dot * dot <= cosine * cosine * site.normal.square()) {
            out[i] = UINT32_MAX;
            return;
        }
        auto hit = tree.nearest({site.position + eye * offset, eye}, site.face);
        out[i] = hit.face == count ? 0 : uint32_t(hit.face + 1);
    });
    rays::write_hits(codes);
}
} // namespace visibility
