#pragma once
#include "spline.cuh"
#include "jacobian.cuh"
#include "estimate.cuh"
#include <algorithm>
#include <string_view>

void registration_basis(cublasHandle_t handle, std::string_view job, Index cache_bytes, bool compact) {
    bool estimate = job == "estimate", gradient = job == "jacobian";
    Index lanes = gradient ? 3 : 1;
    auto n = read_one<Index>(), count = read_one<Index>(), columns = read_one<Index>();
    V center = read_one<V>();
    double radius = read_one<double>();
    Index rows = count + 4;
    Buffer<V> sites = read_array<V>(count);
    Buffer<double> coefficients = read_array<double>(rows * columns);
    auto ramp_count = read_one<Index>();
    Buffer<Ramp> ramps = read_array<Ramp>(ramp_count);
    auto limits = ptr(ramps);
    Buffer<V> points = read_array<V>(n);
    // A feature matrix for the whole skin can dwarf the atlas. Only QR needs all mapped rows at once.
    Index tile = std::clamp<Index>(cache_bytes / sizeof(double) / lanes / (rows + columns), 1, n);
    Buffer<double> features(rows * tile * lanes), mapped(columns * lanes * (estimate ? n : tile));
    thrust::host_vector<float> host(estimate ? 0 : columns * tile * lanes);
    auto p = ptr(points), s = ptr(sites);
    auto a = ptr(features);
    const double one = 1., zero = 0.;
    for (Index start = 0; start < n; start += tile) {
        Index batch = std::min(tile, n - start);
        each(batch * rows, [=] __device__(Index i) {
            auto sample = i / rows, j = i % rows;
            V point = p[start + sample];
            V x = (point - center) * (1. / radius);
            if (gradient) {
                auto blend = falloff(point, limits, ramp_count);
                V d = feature_gradient(x, s, count, j, compact, blend, radius);
                auto dst = a + sample * rows * lanes + j;
                dst[0] = d.x;
                dst[rows] = d.y;
                dst[2 * rows] = d.z;
            } else
                a[i] = feature(x, s, count, j, compact);
        });
        auto out = ptr(mapped) + (estimate ? start * columns : 0);
        auto status = cublasDgemm_64(handle, CUBLAS_OP_T, CUBLAS_OP_N, columns, batch * lanes, rows, &one,
                                      ptr(coefficients), rows, a, rows, &zero, out, columns);
        if (status != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("registration basis product failed");
        if (gradient) {
            Index stride = columns / 3;
            each(batch * stride, [=] __device__(Index i) {
                Index sample = i / stride;
                auto point = p[start + sample];
                finish_jacobian(out + sample * columns * lanes, stride, i % stride, point,
                                falloff(point, limits, ramp_count));
            });
        } else if (ramp_count) {
            each(batch, [=] __device__(Index i) {
                auto point = p[start + i];
                double w = falloff(point, limits, ramp_count).weight;
                auto row = out + i * columns;
                for (Index j = 0; j < columns; ++j)
                    row[j] *= w;
                // Each axis starts with the mapped position, followed by control derivatives.
                row[0] += point.x * (1. - w);
                row[columns / 3] += point.y * (1. - w);
                row[2 * (columns / 3)] += point.z * (1. - w);
            });
        }
        if (!estimate) {
            thrust::copy_n(mapped.begin(), batch * columns * lanes, host.begin());
            fwrite(host.data(), sizeof(float), batch * columns * lanes, stdout);
        }
    }
    if (estimate)
        estimate_controls(handle, n, columns / 3 - 1, ptr(mapped));
}
