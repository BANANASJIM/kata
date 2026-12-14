#pragma once
#include "../../cuda/vectors.cuh"

// Each element writes its own corners. Gather in a fixed order to make replay reproducible.
struct Gather {
    Buffer<Index> starts, slots;
    Gather(Index n, const std::vector<Index> &keys) {
        std::vector<Index> rows(n + 1), order(keys.size());
        for (auto i : keys)
            ++rows.at(i + 1);
        for (Index i = 0; i < n; ++i)
            rows[i + 1] += rows[i];
        starts = rows;
        for (Index i = 0; i < keys.size(); ++i)
            order[rows[keys[i]]++] = i;
        slots = order;
    }
    void collect(const V *input, V *out) {
        auto r = ptr(starts), p = ptr(slots);
        each(starts.size() - 1, [=] __device__(Index i) {
            V g{};
            for (Index j = r[i]; j < r[i + 1]; ++j)
                g = g + input[p[j]];
            out[i] = g;
        });
    }
};

struct Weight {
    Index i;
    double w;
};
struct Basis {
    Buffer<Index> rows;
    Buffer<Weight> weights;
    Buffer<V> samples, grad;
    Basis(Index n)
        : rows(read_array<Index>(n + 1)), weights(read_array<Weight>(rows.back())), samples(n), grad(n) {}
    void sample(V *x) {
        auto r = ptr(rows);
        auto w = ptr(weights);
        auto y = ptr(samples);
        each(samples.size(), [=] __device__(Index i) {
            V s{};
            for (Index j = r[i]; j < r[i + 1]; ++j)
                s = s + x[w[j].i] * w[j].w;
            y[i] = s;
        });
    }
    void transpose(V *out) {
        auto r = ptr(rows);
        auto w = ptr(weights);
        auto g = ptr(grad);
        each(grad.size(), [=] __device__(Index i) {
            for (Index j = r[i]; j < r[i + 1]; ++j)
                out[j] = g[i] * w[j].w;
        });
    }
};
