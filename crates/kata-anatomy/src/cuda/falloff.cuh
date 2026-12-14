#pragma once
#include "vectors.cuh"

struct Ramp {
    V start, axis;
};

struct Influence {
    double weight;
    V gradient;
};

__device__ Influence falloff(V point, const Ramp *ramps, Index count) {
    Influence blend{1., {}};
    for (Index j = 0; j < count; ++j) {
        auto r = ramps[j];
        double t = (point - r.start).dot(r.axis);
        if (t <= 0.)
            return {};
        if (t >= 1.)
            continue;
        double w = t * t * (3. - 2. * t);
        blend.gradient = blend.gradient * w + r.axis * (blend.weight * 6. * t * (1. - t));
        blend.weight *= w;
    }
    return blend;
}
