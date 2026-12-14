#pragma once
#include "vectors.cuh"
#include "estimate.cuh"

Buffer<double> evaluate_basis(cublasHandle_t handle, Index n, Index count, Index columns) {
    V center = read_one<V>();
    double radius = read_one<double>();
    Index rows = count + 4;
    Buffer<V> sites = read_array<V>(count);
    Buffer<double> coefficients = read_array<double>(rows * columns);
    Buffer<V> points = read_array<V>(n);
    Buffer<double> features(rows * n), mapped(columns * n);
    auto p = ptr(points), s = ptr(sites);
    auto a = ptr(features);
    each(n * rows, [=] __device__(Index i) {
        V x = (p[i / rows] - center) * (1. / radius);
        Index j = i % rows;
        if (j < count) {
            double d = (x - s[j]).square();
            a[i] = d == 0. ? 0. : .5 * d * log(d);
        } else {
            double tail[] = {x.x, x.y, x.z, 1.};
            a[i] = tail[j - count];
        }
    });
    // Column-major coefficients share the radial terms across all named directions.
    const double one = 1., zero = 0.;
    auto status = cublasDgemm_64(handle, CUBLAS_OP_T, CUBLAS_OP_N, columns, n, rows, &one, ptr(coefficients),
                                rows, a, rows, &zero, ptr(mapped), columns);
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("registration basis product failed");
    return mapped;
}

void registration_basis(bool estimate) {
    auto n = read_one<Index>(), count = read_one<Index>(), columns = read_one<Index>();
    cublasHandle_t handle;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS initialization failed");
    auto mapped = evaluate_basis(handle, n, count, columns);
    if (estimate) {
        estimate_controls(handle, n, columns / 3 - 1, ptr(mapped));
    } else {
        thrust::host_vector<float> host = mapped;
        fwrite(host.data(), sizeof(float), host.size(), stdout);
    }
    cublasDestroy(handle);
}
