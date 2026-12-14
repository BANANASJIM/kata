#pragma once
#include "vectors.cuh"
#include <cublas_v2.h>
#include <limits>

struct Radial {
    double value, gradient_scale;
};

__device__ Radial radial(double d, bool compact) {
    if (compact) {
        if (d >= 1.)
            return {};
        double r = sqrt(d), a = 1. - r;
        return {a * a * a * a * (4. * r + 1.), -20. * a * a * a};
    }
    if (d == 0.)
        return {};
    double log_d = log(d);
    return {.5 * d * log_d, log_d + 1.};
}

__device__ double feature(V x, const V *sites, Index count, Index j, bool compact) {
    if (j < count) {
        double d = (x - sites[j]).square();
        return radial(d, compact).value;
    }
    double tail[] = {x.x, x.y, x.z, 1.};
    return tail[j - count];
}

void interpolate(cublasHandle_t handle, int rows, int columns, double *matrix, double *values, bool compact) {
    Buffer<double *> table(2);
    table[0] = matrix;
    table[1] = values;
    Buffer<int> pivot(rows), info(1);
    if (cublasDgetrfBatched(handle, rows, ptr(table), rows, ptr(pivot), ptr(info), 1) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("registration factorization failed");
    // The normalized saddle system contains unit entries even for a very small atlas.
    double tolerance = std::numeric_limits<double>::epsilon() * rows;
    if (info[0] || sum(rows, [=] __device__(Index i) -> double {
            return static_cast<double>(fabs(matrix[i * (rows + 1)]) <= tolerance);
        }))
        throw std::runtime_error(compact ? "give distinct local source points" : "give at least four distinct non-coplanar source points");
    int code = 0;
    auto status = cublasDgetrsBatched(handle, CUBLAS_OP_N, rows, columns, ptr(table), rows, ptr(pivot),
                                      ptr(table) + 1, rows, &code, 1);
    if (status != CUBLAS_STATUS_SUCCESS || code)
        throw std::runtime_error("registration interpolation failed");
}

void fit_spline(cublasHandle_t handle, bool compact) {
    auto count = read_one<Index>(), columns = read_one<Index>();
    Index rows = compact ? count : count + 4;
    if (rows > std::numeric_limits<int>::max() || columns > std::numeric_limits<int>::max())
        throw std::runtime_error("registration system exceeds int32");
    Buffer<V> sites = read_array<V>(count);
    Buffer<double> targets = read_array<double>(columns * count);
    Buffer<double> system(rows * rows), solution(rows * columns);
    auto s = ptr(sites);
    auto a = ptr(system), b = ptr(solution), t = ptr(targets);
    // The affine tail also constrains the radial weights. Its bottom-right block stays zero.
    each(rows * count, [=] __device__(Index i) {
        auto j = i % rows, k = i / rows;
        a[i] = feature(s[k], s, count, j, compact);
        if (j >= count)
            a[j * rows + k] = a[i];
    });
    each(columns * count, [=] __device__(Index i) { b[(i / count) * rows + i % count] = t[i]; });
    interpolate(handle, rows, columns, a, b, compact);
    thrust::host_vector<double> host = solution;
    fwrite(host.data(), sizeof(double), host.size(), stdout);
}
