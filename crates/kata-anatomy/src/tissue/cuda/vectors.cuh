#pragma once
#include <chrono>
#include <cstdio>
#include <cuda_runtime.h>
#include <stdexcept>
#include <thrust/device_vector.h>
#include <thrust/for_each.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/reduce.h>
#include <thrust/transform_reduce.h>
#include <vector>

using Index = uint64_t;
struct V {
    double x, y, z;
    __device__ V operator+(V b) const { return {x + b.x, y + b.y, z + b.z}; }
    __device__ V operator-(V b) const { return {x - b.x, y - b.y, z - b.z}; }
    __device__ V operator*(double s) const { return {x * s, y * s, z * s}; }
    __device__ double dot(V b) const { return x * b.x + y * b.y + z * b.z; }
    __device__ double square() const { return dot(*this); }
    __device__ V cross(V b) const { return {y * b.z - z * b.y, z * b.x - x * b.z, x * b.y - y * b.x}; }
    __device__ V unit() const { return *this * rsqrt(square()); }
};

template <class T> using Buffer = thrust::device_vector<T>;
template <class T> T *ptr(Buffer<T> &v) { return thrust::raw_pointer_cast(v.data()); }

template <class F> void each(Index n, F f) { thrust::for_each_n(thrust::counting_iterator<Index>(0), n, f); }
template <class F> double sum(Index n, F f) {
    auto first = thrust::counting_iterator<Index>(0);
    return thrust::transform_reduce(first, first + n, f, 0., thrust::plus<double>());
}

template <class T> std::vector<T> read_array(Index n) {
    std::vector<T> out(n);
    if (fread(out.data(), sizeof(T), n, stdin) != n)
        throw std::runtime_error("Incomplete tissue input");
    return out;
}

template <class T> T read_one() { return read_array<T>(1)[0]; }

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
