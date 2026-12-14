#pragma once
#include "spline.cuh"
#include "falloff.cuh"

struct Atlas {
    Index n, count;
    V center;
    double radius;
    V col_x, col_y, col_z, offset;
};

struct Mapped {
    V point;
    double determinant;
};

void register_points(bool compact) {
    auto model = read_one<Atlas>();
    Buffer<V> sites = read_array<V>(model.count);
    Buffer<V> weights = read_array<V>(model.count);
    auto count = read_one<Index>();
    Buffer<Ramp> ramps = read_array<Ramp>(count);
    auto limits = ptr(ramps);
    Buffer<V> points = read_array<V>(model.n);
    Buffer<Mapped> output(model.n);
    auto p = ptr(points), s = ptr(sites), w = ptr(weights);
    auto q = ptr(output);
    each(model.n, [=] __device__(Index i) {
        V x = (p[i] - model.center) * (1. / model.radius);
        V result = model.col_x * x.x + model.col_y * x.y + model.col_z * x.z + model.offset;
        V a = model.col_x, b = model.col_y, c = model.col_z;
        for (Index j = 0; j < model.count; ++j) {
            V delta = x - s[j];
            double d = delta.square();
            if (compact && d >= 1.)
                continue;
            Radial term = radial(d, compact);
            result = result + w[j] * term.value;
            V grad = delta * term.gradient_scale;
            a = a + w[j] * grad.x;
            b = b + w[j] * grad.y;
            c = c + w[j] * grad.z;
        }
        if (count) {
            auto [weight, gradient] = falloff(p[i], limits, count);
            // Differentiate the blended displacement in normalized spline coordinates.
            V delta = result - p[i];
            double rest = (1. - weight) * model.radius;
            a = a * weight + V{rest, 0., 0.} + delta * (model.radius * gradient.x);
            b = b * weight + V{0., rest, 0.} + delta * (model.radius * gradient.y);
            c = c * weight + V{0., 0., rest} + delta * (model.radius * gradient.z);
            result = p[i] + delta * weight;
        }
        q[i] = {result, a.dot(b.cross(c)) / (model.radius * model.radius * model.radius)};
    });
    thrust::host_vector<Mapped> host = output;
    fwrite(host.data(), sizeof(Mapped), model.n, stdout);
}
