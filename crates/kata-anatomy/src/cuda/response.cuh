#pragma once
#include "vectors.cuh"

namespace response {
struct Sample {
    Index vertices[3];
    double weights[3];
    V gradient;
};

void run() {
    auto count = read_one<Index>(), columns = read_one<Index>(), points = read_one<Index>();
    Buffer<Sample> samples = read_array<Sample>(count);
    Buffer<float> vectors = read_array<float>(points * 3 * columns);
    Buffer<float> result(count * columns);
    auto hits = ptr(samples);
    auto data = ptr(vectors), out = ptr(result);
    each(count * columns, [=] __device__(Index i) {
        const auto &hit = hits[i / columns];
        V motion{};
        for (Index j = 0; j < 3; ++j) {
            const float *p = data + hit.vertices[j] * 3 * columns + i % columns;
            motion = motion + V{p[0], p[columns], p[2 * columns]} * hit.weights[j];
        }
        out[i] = static_cast<float>(hit.gradient.dot(motion));
    });
    thrust::host_vector<float> host = result;
    fwrite(host.data(), sizeof(float), host.size(), stdout);
}
}
