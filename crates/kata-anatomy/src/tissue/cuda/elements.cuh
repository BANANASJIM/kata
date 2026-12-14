#pragma once
#include "vectors.cuh"

struct Matrix {
    V a, b, c;
    __device__ V apply(V d) const { return a * d.x + b * d.y + c * d.z; }
    __device__ Matrix cofactor() const { return {b.cross(c), c.cross(a), a.cross(b)}; }
    __device__ double inner(Matrix q) const { return a.dot(q.a) + b.dot(q.b) + c.dot(q.c); }
    __device__ Matrix stress(Matrix q, double mu, double pressure) const {
        return {a * mu + q.a * pressure, b * mu + q.b * pressure, c * mu + q.c * pressure};
    }
};

struct Tet {
    Index ids[4];
    Matrix inv;
    double volume, mu, kappa;
    __device__ Matrix deformation(const V *x) const {
        V a = x[ids[0]];
        Matrix d{x[ids[1]] - a, x[ids[2]] - a, x[ids[3]] - a};
        return {d.apply(inv.a), d.apply(inv.b), d.apply(inv.c)};
    }
    __device__ double energy(const V *x, const V *from, V *g, double barrier) const {
        Matrix f = deformation(x), c = f.cofactor();
        double j = f.a.dot(c.a);
        // Positive Bernstein coefficients bound the determinant along the entire
        // step.
        if (from) {
            Matrix a = deformation(from);
            if (!(a.cofactor().inner(f) > 0 && c.inner(a) > 0))
                return HUGE_VAL;
        }
        if (!(j > 0))
            return HUGE_VAL;
        double d = j - 1, pressure = kappa * d - mu;
        double density = 0.5 * kappa * d * d + mu * (0.5 * (f.inner(f) - 3) - d);
        if (j < barrier) {
            double r = j / barrier, t = r - 1, penalty = kappa * t * t * t / (r * r);
            density += 0.5 * penalty * t;
            pressure += penalty * (1 + 1 / r) / barrier;
        }
        auto p = f.stress(c, mu, pressure);
        g[1] = p.apply({inv.a.x, inv.b.x, inv.c.x}) * volume;
        g[2] = p.apply({inv.a.y, inv.b.y, inv.c.y}) * volume;
        g[3] = p.apply({inv.a.z, inv.b.z, inv.c.z}) * volume;
        g[0] = (g[1] + g[2] + g[3]) * (-1);
        return density * volume;
    }
};

struct Bond {
    double compression, separation, tangent;
    __device__ double energy(const V *base, const V *skin, const Index *ids, const Index *other, double area,
                             V *g) const {
        V a = base[ids[0]], u = base[ids[1]] - a, v = base[ids[2]] - a, n = u.cross(v).unit();
        V dn{};
        double total = 0;
        for (int j = 0; j < 3; ++j) {
            V delta = skin[other[j]] - base[ids[j]];
            double gap = delta.dot(n), normal = (gap < 0 ? compression : separation);
            double pressure = (normal - tangent) * gap;
            g[j + 3] = (delta * tangent + n * pressure) * (area / 3);
            g[j] = g[j + 3] * (-1);
            dn = dn + delta * (pressure * area / 3);
            total += 0.5 * delta.dot(g[j + 3]);
        }
        V dc = (dn - n * dn.dot(n)) * rsqrt(u.cross(v).square()), du = v.cross(dc), dv = dc.cross(u);
        g[0] = g[0] - du - dv;
        g[1] = g[1] + du;
        g[2] = g[2] + dv;
        return total;
    }
};

struct Interface {
    Index ids[6];
    double area;
    Bond bond;
    __device__ double energy(const V *x, V *g) const { return bond.energy(x, x, ids, ids + 3, area, g); }
};

struct Wedge {
    Index ids[4];
    double area, clearance, compression;
    __device__ double energy(const V *x, V *g) const {
        V a = x[ids[0]], u = x[ids[1]] - a, v = x[ids[2]] - a, w = x[ids[3]] - a;
        V n = u.cross(v);
        double strain = fmin(n.dot(w) / (2 * area * clearance) - 1, 0.);
        double pressure = compression * clearance * strain * strain * strain;
        g[1] = v.cross(w) * (pressure / 6);
        g[2] = w.cross(u) * (pressure / 6);
        g[3] = n * (pressure / 6);
        g[0] = (g[1] + g[2] + g[3]) * (-1);
        return area * pressure * clearance * strain / 12;
    }
};

struct Material {
    Bond bond;
    double scale2, area_modulus;
};

struct Face {
    Index ids[3];
    double area;
    __device__ double energy(const V *base, const V *skin, V *g, Material m) const {
        double total = m.bond.energy(base, skin, ids, ids, area, g);
        V du, dv;
        V u, v;
        u = skin[ids[1]] - skin[ids[0]];
        v = skin[ids[2]] - skin[ids[0]];
        V w = u.cross(v);
        double rest = area * m.scale2, ratio = 0.5 * sqrt(w.square()) / rest;
        V derivative = w.unit() * (0.25 * m.area_modulus * (1 - 1 / (ratio * ratio)));
        du = v.cross(derivative);
        dv = derivative.cross(u);
        g[3] = g[3] - du - dv;
        g[4] = g[4] + du;
        g[5] = g[5] + dv;
        return total + 0.5 * rest * m.area_modulus * (ratio - 1) * (ratio - 1) / ratio;
    }
};

struct Spring {
    Index ids[2];
    double length, k;
    __device__ double energy(const V *skin, V *g, bool unilateral) const {
        V d = skin[ids[1]] - skin[ids[0]];
        if (unilateral && d.square() >= length * length) {
            g[0] = g[1] = V{};
            return 0;
        }
        double delta = sqrt(d.square()) - length;
        g[1] = d.unit() * (k * delta);
        g[0] = g[1] * (-1);
        return 0.5 * k * delta * delta;
    }
};

struct Hinge {
    Index ids[4];
    double c0, s0, k;
    __device__ double energy(const V *skin, V *g) const {
        V a = skin[ids[0]], ab = skin[ids[1]] - a, ac = skin[ids[2]] - a, ad = skin[ids[3]] - a;
        V u = ab.cross(ac), v = ad.cross(ab);
        double l = sqrt(ab.square()), inv = rsqrt(u.square() * v.square());
        double c = u.dot(v) * inv, s = ab.dot(u.cross(v)) * inv / l, moment = k * (s * c0 - c * s0);
        g[2] = u * (-moment * l / u.square());
        g[3] = v * (-moment * l / v.square());
        g[1] = (g[2] * ac.dot(ab) + g[3] * ad.dot(ab)) * (-1 / ab.square());
        g[0] = (g[1] + g[2] + g[3]) * (-1);
        return k * (1 - c * c0 - s * s0);
    }
};
