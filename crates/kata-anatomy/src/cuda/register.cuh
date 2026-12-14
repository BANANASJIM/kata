#pragma once
#include "spline.cuh"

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
        q[i] = {result, a.dot(b.cross(c)) / (model.radius * model.radius * model.radius)};
    });
    thrust::host_vector<Mapped> host = output;
    fwrite(host.data(), sizeof(Mapped), model.n, stdout);
}
