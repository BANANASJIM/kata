#pragma once
#include "vectors.cuh"
#include <cublas_v2.h>
#include <limits>

void estimate_controls(cublasHandle_t handle, Index n, Index k, const double *basis) {
    bool projected = read_one<Index>();
    auto equations = n * (projected ? 1 : 3);
    auto rows = equations + k;
    if (rows > std::numeric_limits<int>::max())
        throw std::runtime_error("cuBLAS QR row count exceeds int32");
    Buffer<V> targets = read_array<V>(n);
    Buffer<V> directions = read_array<V>(projected ? n : 0);
    Buffer<double> penalties = read_array<double>(k);
    Buffer<double> system(rows * (k + 1));
    auto goal = ptr(targets), axis = ptr(directions);
    auto reg = ptr(penalties), mat = ptr(system);
    // First column holds b, then A. A diagonal prior holds unseen directions close to their input values.
    each(system.size(), [=] __device__(Index index) {
        auto j = index / rows, i = index % rows;
        if (i >= equations) {
            mat[index] = j == i - equations + 1 ? reg[i - equations] : 0.;
            return;
        }
        auto sample = projected ? i : i / 3;
        auto col = basis + sample * 3 * (k + 1) + j;
        V v = {col[0], col[k + 1], col[2 * (k + 1)]};
        if (j == 0)
            v = goal[sample] - v;
        mat[index] = projected ? v.dot(axis[sample]) : (i % 3 == 0 ? v.x : (i % 3 == 1 ? v.y : v.z));
    });
    Buffer<double *> table(2);
    table[0] = mat;
    table[1] = mat + rows;
    Buffer<int> info(1);
    int code = 0;
    auto status = cublasDgelsBatched(handle, CUBLAS_OP_N, rows, k, 1, ptr(table) + 1, rows, ptr(table),
                                     rows, &code, ptr(info), 1);
    if (status != CUBLAS_STATUS_SUCCESS || code || info[0])
        throw std::runtime_error("registration least squares failed");
    each(n, [=] __device__(Index i) {
        auto col = basis + i * 3 * (k + 1);
        V delta = V{col[0], col[k + 1], col[2 * (k + 1)]} - goal[i];
        for (Index j = 0; j < k; ++j) {
            ++col;
            delta = delta + V{col[0], col[k + 1], col[2 * (k + 1)]} * mat[j];
        }
        mat[k + i] = projected ? delta.dot(axis[i]) : sqrt(delta.square());
    });
    thrust::host_vector<double> answer(system.begin(), system.begin() + k + n);
    fwrite(answer.data(), sizeof(double), answer.size(), stdout);
}
