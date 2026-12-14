#pragma once
#include "spline.cuh"
#include "falloff.cuh"

__device__ V feature_gradient(V x, const V *sites, Index count, Index j, bool compact,
                              Influence blend, double radius) {
    if (j < count) {
        V delta = x - sites[j];
        auto r = radial(delta.square(), compact);
        return delta * (blend.weight * r.gradient_scale / radius) + blend.gradient * r.value;
    }
    V d{double(j == count), double(j == count + 1), double(j == count + 2)};
    return d * (blend.weight / radius) + blend.gradient * feature(x, sites, count, j, compact);
}

// BLAS batches by input axis. Transpose each 3x3 block and differentiate the remaining (1-w)p term.
__device__ void finish_jacobian(double *row, Index stride, Index control, V p, Influence blend) {
    double g[] = {blend.gradient.x, blend.gradient.y, blend.gradient.z};
    double x[] = {p.x, p.y, p.z};
    for (Index i = 0; i < 3; ++i) {
        for (Index j = i; j < 3; ++j) {
            auto &a = row[(3 * i + j) * stride + control];
            auto &b = row[(3 * j + i) * stride + control];
            double tmp = a;
            a = b;
            b = tmp;
            if (control == 0) {
                a -= x[i] * g[j];
                if (i == j)
                    a += 1. - blend.weight;
                else
                    b -= x[j] * g[i];
            }
        }
    }
}
