#pragma once
#include "solve.cuh"

namespace drape {
struct Band {
    Index end, anchor;
    double inner, outer, radius, lift;
};

struct Load {
    double mobility, offset;
};

__device__ Load pressure(V p, Index count, const Band *bands, const V *path) {
    double mobility = 0, lift = 0, support = 0, free = 1;
    Index start = 0;
    for (Index i = 0; i < count; ++i) {
        Band band = bands[i];
        double d2 = (p - path[start]).square();
        for (Index j = start + 1; j < band.end; ++j) {
            V edge = path[j] - path[j - 1], delta = p - path[j - 1];
            double t = edge.square() ? fmin(1., fmax(0., edge.dot(delta) / edge.square())) : 0.;
            d2 = fmin(d2, (delta - edge * t).square());
        }
        start = band.end;
        if (d2 >= band.outer * band.outer)
            continue;
        double d = sqrt(d2);
        double t = fmin(1., (band.outer - d) / (band.outer - band.inner));
        double w = t * t * (3. - 2. * t);
        if (band.anchor) {
            free = fmin(free, 1. - w);
            continue;
        }
        mobility = fmax(mobility, w);
        support = fmax(support, w * (band.radius - d));
        lift += w * band.lift;
    }
    return {mobility * free, (support + lift) * free};
}

struct Corner {
    Index b, c;
    double wb, wc;
};

struct System {
    Index n;
    const Index *rows;
    Corner *links;
    double *scale;

    __device__ V assemble(Index i, const Index *slots, const Index *indices, const V *x, Load load, double h2) const {
        if (!load.mobility)
            return {};
        double area = 0, diagonal = 0;
        V normal{}, laplace{};
        for (Index j = rows[i]; j < rows[i + 1]; ++j) {
            Index slot = slots[j], base = slot / 3 * 3;
            Index b = indices[base + (slot + 1) % 3], c = indices[base + (slot + 2) % 3];
            V u = x[b] - x[i], v = x[c] - x[i], cross = u.cross(v);
            double twice = sqrt(cross.square());
            if (!twice) {
                links[j] = {};
                continue;
            }
            double wb = h2 * v.dot(v - u) / (2. * twice), wc = h2 * u.dot(u - v) / (2. * twice);
            links[j] = {b, c, wb, wc};
            diagonal += wb + wc;
            laplace = laplace + u * wb + v * wc;
            normal = normal + cross;
            area += twice / 6.;
        }
        if (!area)
            return {};
        // Symmetric Jacobi scaling of the mass-lumped membrane with a softer tether in active bands.
        double mass = area / load.mobility;
        scale[i] = rsqrt(mass + diagonal);
        V target = load.offset ? normal.unit() * (mass * load.offset) : V{};
        return (laplace + target) * scale[i];
    }

    __device__ V apply(Index i, const V *p) const {
        if (!scale[i])
            return {};
        V v{};
        for (Index j = rows[i]; j < rows[i + 1]; ++j) {
            Corner c = links[j];
            v = v + p[c.b] * (scale[c.b] * c.wb) + p[c.c] * (scale[c.c] * c.wc);
        }
        return p[i] - v * scale[i];
    }
};

struct Progress {
    Index iterations;
    double relative;
};

Progress balance(System system, V *x, V *r, Index limit, double tolerance) {
    Index n = system.n;
    Buffer<V> direction(n), product(n);
    auto p = ptr(direction), q = ptr(product);
    each(n, [=] __device__(Index i) { p[i] = r[i]; });
    double initial = dot(n, r, r), norm = initial;
    Index it = 0;
    while (it < limit && norm > initial * tolerance * tolerance) {
        each(n, [=] __device__(Index i) { q[i] = system.apply(i, p); });
        double step = norm / dot(n, p, q);
        add(n, x, x, p, step);
        add(n, r, r, q, -step);
        double next = dot(n, r, r);
        add(n, p, r, p, next / norm);
        norm = next;
        ++it;
    }
    return {it, initial ? std::sqrt(norm / initial) : 0.};
}

__device__ V rounded(V p) {
    return {float(p.x), float(p.y), float(p.z)};
}

void run() {
    Index n = read_one<Index>(), corners = read_one<Index>(), count = read_one<Index>();
    Index length = read_one<Index>(), limit = read_one<Index>();
    double h = read_one<double>(), tolerance = read_one<double>();
    Buffer<Band> bands = read_array<Band>(count);
    Buffer<V> path = read_array<V>(length), points = read_array<V>(n);
    auto keys = read_array<Index>(corners);
    Gather neighbors(n, keys);
    Buffer<Index> indices(keys);
    Buffer<Corner> links(corners);
    Buffer<double> scale(n);
    System system{n, ptr(neighbors.starts), ptr(links), ptr(scale)};
    Buffer<V> residual(n), delta(n);
    auto x = ptr(points), r = ptr(residual), d = ptr(delta), centres = ptr(path);
    auto slots = ptr(neighbors.slots), faces = ptr(indices);
    auto zones = ptr(bands);
    each(n, [=] __device__(Index i) {
        Load load = pressure(x[i], count, zones, centres);
        r[i] = system.assemble(i, slots, faces, x, load, h * h);
    });
    Progress report = balance(system, d, r, limit, tolerance);
    each(n, [=] __device__(Index i) { d[i] = d[i] * system.scale[i]; });
    Buffer<unsigned char> reversed(corners / 3);
    auto flags = ptr(reversed);
    each(corners / 3, [=] __device__(Index i) {
        Index a = faces[3 * i], b = faces[3 * i + 1], c = faces[3 * i + 2];
        V before = (x[b] - x[a]).cross(x[c] - x[a]);
        V p = rounded(x[a] + d[a]);
        V after = (rounded(x[b] + d[b]) - p).cross(rounded(x[c] + d[c]) - p);
        flags[i] = before.square() ? before.dot(after) <= 0. : 2;
    });
    thrust::host_vector<unsigned char> labels = reversed;
    thrust::host_vector<V> host = delta;
    fwrite(&report, sizeof(report), 1, stdout);
    fwrite(host.data(), sizeof(V), n, stdout);
    fwrite(labels.data(), sizeof(unsigned char), labels.size(), stdout);
}
} // namespace drape
