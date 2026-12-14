#pragma once
#include "solve.cuh"

namespace drape {
struct Band {
    Index end, anchor;
    double inner, outer, radius;
};

struct Term {
    Index band, offset;
};

struct Influence {
    double distance, weight, lift_weight;
};

__device__ Influence influence(V p, Index i, const Band *bands, const V *path, const double *weights) {
    Band band = bands[i];
    Index start = i ? bands[i - 1].end : 0;
    double d2 = (p - path[start]).square(), lift = weights[0];
    for (Index j = start + 1; j < band.end; ++j) {
        V a = path[j - 1], edge = path[j] - a, delta = p - a;
        double t = edge.square() ? fmin(1., fmax(0., edge.dot(delta) / edge.square())) : 0.;
        double candidate = (delta - edge * t).square();
        if (candidate < d2) {
            d2 = candidate;
            lift = (1. - t) * weights[j - start - 1] + t * weights[j - start];
        }
    }
    if (d2 >= band.outer * band.outer)
        return {};
    double d = sqrt(d2);
    double t = fmin(1., (band.outer - d) / (band.outer - band.inner));
    double w = t * t * (3. - 2. * t);
    return {d, w, w * lift};
}

struct Load {
    double mobility, offset, free;
};

__device__ Load pressure(V p, Index count, const Band *bands, const V *path, const double *weights) {
    double mobility = 0, lift = 0, support = 0, free = 1;
    for (Index i = 0; i < count; ++i) {
        Band band = bands[i];
        Index first = i ? bands[i - 1].end : 0;
        auto [d, w, amplitude] = influence(p, i, bands, path, weights + first);
        if (band.anchor) {
            free = fmin(free, 1. - w);
            continue;
        }
        mobility = fmax(mobility, w);
        support = fmax(support, w * (band.radius - d));
        lift += amplitude;
    }
    return {mobility * free, (support + lift) * free, free};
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
    V fiber;
    bool preserve_rest;
    V *response;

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
            // Rank-one stiffness from the three barycentric gradients along the fiber.
            V axis = fiber.cross(cross) * (1. / twice);
            double db = -axis.dot(v), dc = axis.dot(u);
            double weight = (db + dc) / (2. * twice);
            wb += db * weight;
            wc += dc * weight;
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
        V unit = normal.square() ? normal.unit() : V{};
        if (response)
            response[i] = unit * (mass * scale[i] * load.free);
        V target = unit * (mass * load.offset);
        // At equilibrium the input already balances its own tension. Penalize displacement gradients only.
        return (preserve_rest ? target : laplace + target) * scale[i];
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

void write_column(System system, Buffer<V> &delta, V *r, Index limit, double tolerance) {
    auto d = ptr(delta);
    Progress report = balance(system, d, r, limit, tolerance);
    each(system.n, [=] __device__(Index i) { d[i] = d[i] * system.scale[i]; });
    thrust::host_vector<V> host = delta;
    fwrite(&report, sizeof(report), 1, stdout);
    fwrite(host.data(), sizeof(V), host.size(), stdout);
}

void run() {
    Index n = read_one<Index>(), corners = read_one<Index>(), count = read_one<Index>();
    Index length = read_one<Index>(), limit = read_one<Index>();
    bool preserve_rest = read_one<Index>();
    double h = read_one<double>(), tolerance = read_one<double>();
    V fiber = read_one<V>();
    Index columns = read_one<Index>(), entries = read_one<Index>(), size = read_one<Index>();
    auto ends = read_array<Index>(columns);
    Buffer<Term> terms = read_array<Term>(entries);
    Buffer<double> weights = read_array<double>(size);
    auto rows = ptr(terms);
    auto gains = ptr(weights);
    Buffer<Band> bands = read_array<Band>(count);
    Buffer<V> path = read_array<V>(length);
    Buffer<V> points = read_array<V>(n);
    auto keys = read_array<Index>(corners);
    Gather neighbors(n, keys);
    Buffer<Index> indices(keys);
    Buffer<Corner> links(corners);
    Buffer<double> scale(n);
    Buffer<V> response(ends.empty() ? 0 : n);
    System system{n, ptr(neighbors.starts), ptr(links), ptr(scale), fiber, preserve_rest,
                  ends.empty() ? nullptr : ptr(response)};
    Buffer<V> residual(n), delta(n);
    auto x = ptr(points), r = ptr(residual), d = ptr(delta);
    auto centres = ptr(path);
    auto slots = ptr(neighbors.slots), faces = ptr(indices);
    auto zones = ptr(bands);
    each(n, [=] __device__(Index i) {
        Load load = pressure(x[i], count, zones, centres, gains);
        r[i] = system.assemble(i, slots, faces, x, load, h * h);
    });
    write_column(system, delta, r, limit, tolerance);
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
    Index first = 0;
    for (Index end : ends) {
        each(n, [=] __device__(Index i) {
            d[i] = {};
            double amplitude = 0.;
            for (Index j = first; j < end; ++j) {
                Term row = rows[j];
                amplitude += influence(x[i], row.band, zones, centres, gains + row.offset).lift_weight;
            }
            r[i] = system.response[i] * amplitude;
        });
        write_column(system, delta, r, limit, tolerance);
        first = end;
    }
    fwrite(labels.data(), sizeof(unsigned char), labels.size(), stdout);
}
} // namespace drape
