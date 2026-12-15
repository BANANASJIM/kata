#pragma once
#include "vectors.cuh"

namespace stencil {
struct Corner {
    Index b, c;
    double wb, wc;
};

__device__ Corner corner(Index slot, const Index *indices, const V *x, double &twice, V &cross, double h2, V fiber) {
    Index base = slot / 3 * 3;
    Index i = indices[slot], b = indices[base + (slot + 1) % 3], c = indices[base + (slot + 2) % 3];
    V u = x[b] - x[i], v = x[c] - x[i];
    cross = u.cross(v);
    twice = sqrt(cross.square());
    if (!twice)
        return {};
    double wb = h2 * v.dot(v - u) / (2. * twice), wc = h2 * u.dot(u - v) / (2. * twice);
    // Rank-one stiffness from the three barycentric gradients along the fiber.
    V axis = fiber.cross(cross) * (1. / twice);
    double db = -axis.dot(v), dc = axis.dot(u);
    double weight = (db + dc) / (2. * twice);
    return {b, c, wb + db * weight, wc + dc * weight};
}
}
