#pragma once
#include "vectors.cuh"
#include <cublas_v2.h>
#include <limits>

__device__ double feature(V x, const V *sites, Index count, Index j) {
    if (j < count) {
        double d = (x - sites[j]).square();
        return d == 0. ? 0. : .5 * d * log(d);
    }
    double tail[] = {x.x, x.y, x.z, 1.};
    return tail[j - count];
}

void interpolate(cublasHandle_t handle, int rows, int columns, double *matrix, double *values) {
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
        throw std::runtime_error("give at least four distinct non-coplanar source points");
    int code = 0;
    auto status = cublasDgetrsBatched(handle, CUBLAS_OP_N, rows, columns, ptr(table), rows, ptr(pivot),
                                      ptr(table) + 1, rows, &code, 1);
    if (status != CUBLAS_STATUS_SUCCESS || code)
        throw std::runtime_error("registration interpolation failed");
}

void fit_spline(cublasHandle_t handle) {
    auto count = read_one<Index>(), columns = read_one<Index>();
    Index rows = count + 4;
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
        a[i] = feature(s[k], s, count, j);
        if (j >= count)
            a[j * rows + k] = a[i];
    });
    each(columns * count, [=] __device__(Index i) { b[(i / count) * rows + i % count] = t[i]; });
    interpolate(handle, rows, columns, a, b);
    thrust::host_vector<double> host = solution;
    fwrite(host.data(), sizeof(double), host.size(), stdout);
}
