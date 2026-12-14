#pragma once
#include "spline.cuh"
#include "estimate.cuh"
#include <algorithm>

void registration_basis(cublasHandle_t handle, bool estimate, Index cache_bytes, bool compact) {
    auto n = read_one<Index>(), count = read_one<Index>(), columns = read_one<Index>();
    V center = read_one<V>();
    double radius = read_one<double>();
    Index rows = count + 4;
    Buffer<V> sites = read_array<V>(count);
    Buffer<double> coefficients = read_array<double>(rows * columns);
    Buffer<V> points = read_array<V>(n);
    // A feature matrix for the whole skin can dwarf the atlas. Only QR needs all mapped rows at once.
    Index tile = std::clamp<Index>(cache_bytes / sizeof(double) / (rows + columns), 1, n);
    Buffer<double> features(rows * tile), mapped(columns * (estimate ? n : tile));
    thrust::host_vector<float> host(estimate ? 0 : columns * tile);
    auto p = ptr(points), s = ptr(sites);
    auto a = ptr(features);
    const double one = 1., zero = 0.;
    for (Index start = 0; start < n; start += tile) {
        Index batch = std::min(tile, n - start);
        each(batch * rows, [=] __device__(Index i) {
            V x = (p[start + i / rows] - center) * (1. / radius);
            a[i] = feature(x, s, count, i % rows, compact);
        });
        auto out = ptr(mapped) + (estimate ? start * columns : 0);
        auto status = cublasDgemm_64(handle, CUBLAS_OP_T, CUBLAS_OP_N, columns, batch, rows, &one,
                                      ptr(coefficients), rows, a, rows, &zero, out, columns);
        if (status != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("registration basis product failed");
        if (!estimate) {
            thrust::copy_n(mapped.begin(), batch * columns, host.begin());
            fwrite(host.data(), sizeof(float), batch * columns, stdout);
        }
    }
    if (estimate)
        estimate_controls(handle, n, columns / 3 - 1, ptr(mapped));
}
