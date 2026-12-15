#pragma once
#include "../../cuda/vectors.cuh"
#include <thrust/binary_search.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

// Each element writes its own corners. Gather in a fixed order to make replay reproducible.
struct Gather {
    Buffer<Index> starts, slots;
    Gather(Index n, const std::vector<Index> &keys) : starts(n + 1), slots(keys.size()) {
        Buffer<Index> nodes = keys;
        thrust::sequence(slots.begin(), slots.end(), Index{0});
        thrust::stable_sort_by_key(nodes.begin(), nodes.end(), slots.begin());
        auto row = thrust::counting_iterator<Index>(0);
        thrust::lower_bound(nodes.begin(), nodes.end(), row, row + starts.size(), starts.begin());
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
