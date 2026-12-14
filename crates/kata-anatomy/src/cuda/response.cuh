#pragma once
#include "vectors.cuh"

namespace response {
struct Sample {
    Index vertices[3];
    double weights[3];
    V gradient;
};

__device__ V field(const float *p, Index columns) {
    return {p[0], p[columns], p[2 * columns]};
}

void run() {
    auto count = read_one<Index>(), columns = read_one<Index>(), points = read_one<Index>();
    bool relative = read_one<Index>();
    Buffer<Sample> samples = read_array<Sample>(count);
    Buffer<float> vectors = read_array<float>((points + (relative ? count : 0)) * 3 * columns);
    Buffer<float> result(count * columns);
    auto hits = ptr(samples);
    auto data = ptr(vectors), out = ptr(result);
    each(count * columns, [=] __device__(Index i) {
        Index row = i / columns;
        const auto &hit = hits[row];
        const float *column = data + i % columns;
        V motion{};
        for (Index j = 0; j < 3; ++j)
            motion = motion + field(column + hit.vertices[j] * 3 * columns, columns) * hit.weights[j];
        if (relative)
            motion = motion - field(column + (points + row) * 3 * columns, columns);
        out[i] = static_cast<float>(hit.gradient.dot(motion));
    });
    thrust::host_vector<float> host = result;
    fwrite(host.data(), sizeof(float), host.size(), stdout);
}
}
