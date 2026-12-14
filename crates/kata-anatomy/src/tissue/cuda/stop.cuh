#pragma once
#include "potential.cuh"

// Compare actual sampled skin to the start of the window, not the trial step
// size.
struct ShapeWindow {
    Index steps;
    double tolerance;
    Buffer<V> prior;
    double peak = 0;

    bool update(Potential &p, Index count) {
        if (!steps)
            return false;
        auto skin = ptr(p.basis.samples) + p.samples;
        if (count) {
            auto start = ptr(prior);
            auto first = thrust::counting_iterator<Index>(0);
            auto diff = thrust::transform_reduce(
                first, first + p.samples, [=] __device__(Index i) -> double { return (skin[i] - start[i]).square(); },
                0., thrust::maximum<double>());
            peak = std::max(peak, std::sqrt(diff));
            if (count % steps)
                return false;
            if (peak <= tolerance)
                return true;
        }
        peak = 0;
        prior.assign(p.basis.samples.begin() + p.samples, p.basis.samples.end());
        return false;
    }
};
